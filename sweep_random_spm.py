#!/usr/bin/env python3
"""
sweep_random_spm.py

For each of 144 hardware configurations, run ./build/stschedule multiple times
using the Random_search_SPM mutation path, collect ML_DATA rows per segment,
sample N_SAMPLES unique full-network spatial-mapping combinations, add leakage
energy to Gemini's dynamic energy, and write everything to a single CSV.

Output columns: mac_dim, tops, bw_dram, bw_noc, ul3_kb, io_type, pkg,
                energy_pJ, delay_ns, mc_cost_usd
Total rows: 144 * N_SAMPLES (skipped configs produce fewer rows).
"""

import csv
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import numpy as np

# ── Fixed hardware parameters ──────────────────────────────────────────────────
XX    = YY   = 8
XCUT  = YCUT = 4       # XX // 2
SS    = 4              # XX // 2
NN    = 2              # ResNet-50
BB    = 64
MM    = 0              # PolarCore
FF    = 1              # E×T cost function
TECH  = "12"           # 12 nm  →  frequency = 1.0 GHz  →  1 cycle = 1 ns
DDR   = "GDDR6X"
RR    = 50            # SA rounds inside stschedule (same as random_experiments.sh)

N_RUNS    = 200        # stschedule invocations per hardware config
N_SAMPLES = 10_000     # unique MC spatial-mapping samples per config
MAX_WORKERS = 72       # concurrent stschedule processes per config

BINARY       = "./build/stschedule"
OUTPUT_CSV   = "sweep_spm_dataset.csv"
NUMERIC_CSV  = "sweep_spm_numeric.csv"   # same as OUTPUT_CSV minus placements/partitions

# ── Sweep axes  (2×3×3×2×2×2 = 144 configs) ───────────────────────────────────
MAC_DIMS   = [512, 1024]
BW_FACTORS = [0.5, 1.0, 2.0]   # ×TOPS  for both DRAM and NoC
UL3_KBS    = [64, 128]
IO_TYPES   = ["UCIe", "XSR"]
PKGS       = ["SI", "OS"]

# ── Leakage model ──────────────────────────────────────────────────────────────
NUM_CORES = XX * YY   # 64

# mW per MAC unit (static component of dynamic-equivalent leakage)
P_DYN_MAC_MW = 0.018 * (3.67 / 1.27) / 2.28 * 0.5

# Raw SRAM leakage in mW per core (before ÷2.28 voltage scaling)
SRAM_LEAK_TABLE: Dict[int, float] = {
    42:   11.96,
    128:  35.9183673,
    256:  69.2117551,
    512:  131.835755,
    1024: 263.640816,
    2048: 527.346939,
    4096: 1054.69388,
}

def _interp_sram_leak(ul3_kb: int) -> float:
    """Linear interpolation for SRAM sizes not in table (e.g. 64 KB)."""
    if ul3_kb in SRAM_LEAK_TABLE:
        return SRAM_LEAK_TABLE[ul3_kb]
    keys = sorted(SRAM_LEAK_TABLE)
    for lo, hi in zip(keys, keys[1:]):
        if lo < ul3_kb < hi:
            t = (ul3_kb - lo) / (hi - lo)
            return SRAM_LEAK_TABLE[lo] + t * (SRAM_LEAK_TABLE[hi] - SRAM_LEAK_TABLE[lo])
    raise ValueError(f"ul3_kb={ul3_kb} KB is outside the SRAM leakage table range "
                     f"[{keys[0]}, {keys[-1]}]")

def leakage_pj(delay_ns: float, mac_dim: int, ul3_kb: int) -> float:
    """
    Total leakage energy in pJ for the full batch execution.

    scale = total_lat_ns (no per-image division – leakage covers the whole batch).
    mW × ns = pJ, consistent with Gemini's energy unit.
    """
    scale = delay_ns
    mac_leak   = P_DYN_MAC_MW * mac_dim * NUM_CORES * scale
    buf_leak   = (SRAM_LEAK_TABLE[42]          / 2.28) * NUM_CORES * scale
    ubuf_leak  = (_interp_sram_leak(ul3_kb)    / 2.28) * NUM_CORES * scale
    other_leak = (1500.0                       / 2.28) * scale
    return mac_leak + buf_leak + ubuf_leak + other_leak

# ── Config generation ──────────────────────────────────────────────────────────
def _all_configs() -> List[dict]:
    cfgs = []
    for mac_dim in MAC_DIMS:
        tops = 2 * mac_dim * XX * YY // 1024   # e.g. 512→64, 2048→256
        for bw_f_d in BW_FACTORS:
            bw_dram = int(round(bw_f_d * tops))
            for bw_f_n in BW_FACTORS:
                bw_noc = int(round(bw_f_n * tops))
                for ul3_kb in UL3_KBS:
                    for io_type in IO_TYPES:
                        for pkg in PKGS:
                            cfgs.append({
                                "mac_dim":  mac_dim,
                                "tops":     tops,
                                "bw_dram":  bw_dram,
                                "bw_noc":   bw_noc,
                                "ul3_kb":   ul3_kb,
                                "io_type":  io_type,
                                "pkg":      pkg,
                            })
    return cfgs

def _make_params(cfg: dict) -> str:
    """Build the stdin string for one stschedule call."""
    # Order matches main.cpp cin:
    # tech mm nn xx yy ss bb rr ff xcut ycut pkg io_type NoP_bw DDR DRAM_bw NoC_bw mac_dim ul3 total_tops
    return (
        f"{TECH} {MM} {NN} {XX} {YY} {SS} {BB} {RR} {FF} "
        f"{XCUT} {YCUT} {cfg['pkg']} {cfg['io_type']} "
        f"{cfg['bw_noc']} {DDR} {cfg['bw_dram']} {cfg['bw_noc']} "
        f"{cfg['mac_dim']} {cfg['ul3_kb']} 0"
    )

# ── stschedule runner & parser ─────────────────────────────────────────────────
def _run_once(params: str) -> str:
    """Launch one stschedule process and return its stdout."""
    result = subprocess.run(
        [BINARY],
        input=params,
        capture_output=True,
        text=True,
    )
    return result.stdout

def _parse_stdout(
    stdout: str,
) -> Tuple[Optional[float], List[Tuple[int, float, float, str, str]]]:
    """
    Parse a single stschedule stdout.

    Returns:
        cost_overall – USD hardware cost (None if line not found)
        rows         – list of (segment_id, energy_pJ, time_ns, placements, partitions)
                       for valid ML_DATA rows only.

    ML_DATA format (internal separators are ';', never ','):
        ML_DATA,<seg_id>,<is_valid>,<energy>,<time>,[core->layer:part;...],[layer->c:b:h:w;...]
    Splitting with maxsplit=6 is therefore safe.
    """
    cost_overall: Optional[float] = None
    rows: List[Tuple[int, float, float, str, str]] = []

    for line in stdout.splitlines():
        if line.startswith("cost_overall:"):
            try:
                cost_overall = float(line.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif line.startswith("ML_DATA,"):
            parts = line.split(",", 6)
            if len(parts) >= 7 and parts[2] == "1":
                try:
                    seg_id     = int(parts[1])
                    energy     = float(parts[3])
                    time_ns    = float(parts[4])
                    placements = parts[5]   # "[core->layer:part;...]"
                    partitions = parts[6].rstrip()  # "[layer->c:b:h:w;...]"
                    rows.append((seg_id, energy, time_ns, placements, partitions))
                except ValueError:
                    pass

    return cost_overall, rows

# ── Per-config data collection ─────────────────────────────────────────────────
# Per segment we keep numeric data in a numpy array for fast sampling and the
# raw placement/partition strings in parallel Python lists.
SegData = Dict[int, dict]   # {seg_id: {'ET': ndarray(M,2), 'P': List[str], 'Q': List[str]}}

def _collect(cfg: dict) -> Tuple[Optional[float], SegData]:
    """
    Run stschedule N_RUNS times for this config (in parallel up to MAX_WORKERS).

    Returns:
        cost_overall – USD hardware cost
        seg_data     – {seg_id: {'ET': ndarray(M,2), 'P': placements_list,
                                 'Q': partitions_list}}
    """
    params = _make_params(cfg)

    seg_ET: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
    seg_P:  Dict[int, List[str]]                 = defaultdict(list)
    seg_Q:  Dict[int, List[str]]                 = defaultdict(list)
    cost_overall: Optional[float] = None

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(_run_once, params) for _ in range(N_RUNS)]
        for fut in as_completed(futures):
            stdout = fut.result()
            co, rows = _parse_stdout(stdout)
            if co is not None and cost_overall is None:
                cost_overall = co
            for seg_id, energy, time_ns, placements, partitions in rows:
                seg_ET[seg_id].append((energy, time_ns))
                seg_P[seg_id].append(placements)
                seg_Q[seg_id].append(partitions)

    seg_data: SegData = {
        k: {
            "ET": np.array(seg_ET[k], dtype=np.float64),
            "P":  seg_P[k],
            "Q":  seg_Q[k],
        }
        for k in seg_ET
    }
    return cost_overall, seg_data

# ── Unique combination sampling ────────────────────────────────────────────────
def _sample_unique(
    seg_data: SegData,
    n: int,
) -> Tuple[np.ndarray, np.ndarray, List[str], List[str]]:
    """
    Independently draw one row per segment and combine across segments.

    Returns:
        total_energies       – ndarray (n_actual,)
        total_times          – ndarray (n_actual,)
        combined_placements  – list of '|'-joined placement strings, one per sample
        combined_partitions  – list of '|'-joined partition strings, one per sample

    Uniqueness is enforced on the index-tuple level (same logic as plot_random_12.py).
    Segments are ordered by ascending seg_id so the '|' join is deterministic.
    """
    seg_ids = sorted(seg_data)
    segs    = [seg_data[k] for k in seg_ids]
    counts  = [len(s["ET"]) for s in segs]
    nseg    = len(segs)

    possible = 1
    for c in counts:
        possible *= c
    n_actual = min(n, possible)

    # Build unique index matrix  shape (n_actual, nseg)
    unique = np.empty((0, nseg), dtype=np.int64)
    while len(unique) < n_actual:
        needed     = n_actual - len(unique)
        batch_size = max(int(needed * 1.2) + 100, needed)
        new_cols   = [np.random.randint(0, c, batch_size) for c in counts]
        new_rows   = np.column_stack(new_cols) if nseg > 1 else new_cols[0].reshape(-1, 1)
        unique     = np.unique(np.vstack([unique, new_rows]), axis=0)
    unique = unique[:n_actual]

    # Sum energy and time
    total_energy = np.zeros(n_actual)
    total_time   = np.zeros(n_actual)
    for i, seg in enumerate(segs):
        idx           = unique[:, i]
        total_energy += seg["ET"][idx, 0]
        total_time   += seg["ET"][idx, 1]

    # Concatenate placement/partition strings across segments with '|'
    combined_placements: List[str] = []
    combined_partitions: List[str] = []
    for row_idx in range(n_actual):
        combined_placements.append(
            "|".join(segs[s]["P"][unique[row_idx, s]] for s in range(nseg))
        )
        combined_partitions.append(
            "|".join(segs[s]["Q"][unique[row_idx, s]] for s in range(nseg))
        )

    return total_energy, total_time, combined_placements, combined_partitions

# ── Main ───────────────────────────────────────────────────────────────────────
CSV_COLS = [
    "mac_dim", "tops", "bw_dram", "bw_noc", "ul3_kb", "io_type", "pkg",
    "energy_pJ", "delay_ns", "mc_cost_usd",
    "placements", "partitions",
]

def main() -> None:
    configs = _all_configs()
    assert len(configs) == 144, f"Expected 144 configs, got {len(configs)}"

    numeric_cols = [c for c in CSV_COLS if c not in ("placements", "partitions")]

    print(f"Sweep: {len(configs)} configs × {N_RUNS} runs × up to {N_SAMPLES} samples")
    print(f"Binary: {BINARY}   Output: {OUTPUT_CSV}  Numeric: {NUMERIC_CSV}\n")

    with (open(OUTPUT_CSV,  "w", newline="") as f,
          open(NUMERIC_CSV, "w", newline="") as fn):
        writer  = csv.DictWriter(f,  fieldnames=CSV_COLS)
        nwriter = csv.DictWriter(fn, fieldnames=numeric_cols)
        writer.writeheader()
        nwriter.writeheader()

        for cfg_idx, cfg in enumerate(configs):
            tag = (f"mac_dim={cfg['mac_dim']} tops={cfg['tops']} "
                   f"bw_dram={cfg['bw_dram']} bw_noc={cfg['bw_noc']} "
                   f"ul3={cfg['ul3_kb']}KB io={cfg['io_type']} pkg={cfg['pkg']}")
            print(f"[{cfg_idx+1:3d}/144] {tag}")

            cost_overall, seg_data = _collect(cfg)

            if not seg_data:
                print(f"         [!] No valid ML_DATA returned – config skipped.\n")
                continue

            total_rows_available = min(
                N_SAMPLES,
                int(np.prod([len(s["ET"]) for s in seg_data.values()]))
            )
            print(f"         segments={len(seg_data)}  "
                  f"rows/seg=[{', '.join(str(len(s['ET'])) for s in seg_data.values())}]  "
                  f"sampling={total_rows_available}  MC=${cost_overall:.4f}")

            energies, times, pls, pts = _sample_unique(seg_data, N_SAMPLES)

            batch = []
            nbatch = []
            for e_dyn, t_ns, pl, pt in zip(energies.tolist(), times.tolist(), pls, pts):
                total_e = e_dyn + leakage_pj(t_ns, cfg["mac_dim"], cfg["ul3_kb"])
                row = {
                    "mac_dim":     cfg["mac_dim"],
                    "tops":        cfg["tops"],
                    "bw_dram":     cfg["bw_dram"],
                    "bw_noc":      cfg["bw_noc"],
                    "ul3_kb":      cfg["ul3_kb"],
                    "io_type":     cfg["io_type"],
                    "pkg":         cfg["pkg"],
                    "energy_pJ":   total_e,
                    "delay_ns":    t_ns,
                    "mc_cost_usd": cost_overall,
                    "placements":  pl,
                    "partitions":  pt,
                }
                batch.append(row)
                nbatch.append({k: row[k] for k in numeric_cols})
            writer.writerows(batch)
            nwriter.writerows(nbatch)
            f.flush()
            fn.flush()
            print(f"         {len(batch)} rows written.\n")

    print(f"Done → {OUTPUT_CSV}")
    print(f"     → {NUMERIC_CSV}")


if __name__ == "__main__":
    main()
