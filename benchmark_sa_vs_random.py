#!/usr/bin/env python3
"""
benchmark_sa_vs_random.py

For a fixed HW config (ResNet-50, 6×6 grid):
  1. Generate a dataset of random spatial mappings (up to 400K combinations).
  2. For each cost (E, D, EDP) and each of 10 seeds:
       - Run SA with rr = 50, 100, 200
       - Sample one random point from the dataset
  3. Exhaustive search = global min from dataset (seed-independent).
  4. Normalize everything to SA-200 per seed; compute geomean across seeds.
  5. Save one bar-chart PDF per cost.
"""

import os
import tempfile
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family":      "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size":        12,
    "axes.titlesize":   12,
    "axes.labelsize":   12,
    "xtick.labelsize":  10,
    "ytick.labelsize":  10,
    "pdf.fonttype":     42,
    "ps.fonttype":      42,
})

# ── Fixed hardware config ──────────────────────────────────────────────────────
TECH    = "12"
MM      = 0            # PolarCore
NN      = 2            # ResNet-50
XX = YY = 6
SS      = XX // 2
BB      = 32
XCUT = YCUT = XX // 2
PKG     = "SI"
IO_TYPE = "UCIe"
BW_NOP  = 100          # GB/s  (NoP)
DDR     = "GDDR6X"
BW_D    = 72           # GB/s  (DRAM)
BW_NOC  = 68           # GB/s  (NoC)
MAC_DIM = 1024
UL3_KB  = 64

BINARY   = "./build/stschedule"
OUT_DIR  = "plots/sa_benchmark"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Leakage model (mW × ns = pJ) ──────────────────────────────────────────────
NUM_CORES    = XX * YY   # 36
P_DYN_MAC_MW = 0.018 * (3.67 / 1.27) / 2.28 * 0.5

SRAM_LEAK_TABLE = {
    42:   11.96,
    128:  35.9183673,
    256:  69.2117551,
    512:  131.835755,
    1024: 263.640816,
    2048: 527.346939,
    4096: 1054.69388,
}

def _interp_sram_leak(ul3_kb):
    if ul3_kb in SRAM_LEAK_TABLE:
        return SRAM_LEAK_TABLE[ul3_kb]
    keys = sorted(SRAM_LEAK_TABLE)
    for lo, hi in zip(keys, keys[1:]):
        if lo < ul3_kb < hi:
            t = (ul3_kb - lo) / (hi - lo)
            return SRAM_LEAK_TABLE[lo] + t * (SRAM_LEAK_TABLE[hi] - SRAM_LEAK_TABLE[lo])
    raise ValueError(f"ul3_kb={ul3_kb} outside leakage table range")

def leakage_pj(delay_ns):
    scale = delay_ns
    return (
        P_DYN_MAC_MW * MAC_DIM * NUM_CORES * scale
        + (SRAM_LEAK_TABLE[42]           / 2.28) * NUM_CORES * scale
        + (_interp_sram_leak(UL3_KB)     / 2.28) * NUM_CORES * scale
        + (1500.0                        / 2.28) * scale
    )

# ── Dataset generation ─────────────────────────────────────────────────────────
N_DATASET_RUNS = 600   # stschedule invocations (200 per ff value → 3 Pareto regions)
RR_DATASET     = 50    # SA rounds per invocation (only matters for schedule search)
N_SAMPLES      = 10_000_000
MAX_WORKERS    = 72

# ── Experiment ─────────────────────────────────────────────────────────────────
N_SEEDS = 10
RR_LIST = [50, 100, 200]

# ── Cost definitions ───────────────────────────────────────────────────────────
# col: 0-indexed column in the stschedule result file
# ff : cost-function flag passed to stschedule
COSTS = {
    "E":   {"ff": -1, "ylabel": "Nomrmalized Energy",  "fname": "benchmark_E.pdf"},
    "D":   {"ff":  0, "ylabel": "Nomrmalized Delay",   "fname": "benchmark_D.pdf"},
    "EDP": {"ff":  1, "ylabel": "Nomrmalized EDP",     "fname": "benchmark_EDP.pdf"},
}

# ──────────────────────────────────────────────────────────────────────────────
def _make_stdin(rr, ff):
    return (f"{TECH} {MM} {NN} {XX} {YY} {SS} {BB} {rr} {ff} "
            f"{XCUT} {YCUT} {PKG} {IO_TYPE} {BW_NOP} {DDR} {BW_D} {BW_NOC} "
            f"{MAC_DIM} {UL3_KB} 0")


# ── Dataset generation ─────────────────────────────────────────────────────────
# Rotate cost functions across runs so the random walk explores different
# Pareto-front regions (energy-optimal, delay-optimal, EDP-optimal).
_DATASET_FF = [1, 0, -1]   # cycled: EDP, delay-only, energy-only

def _run_dataset_once(run_idx):
    ff = _DATASET_FF[run_idx % len(_DATASET_FF)]
    result = subprocess.run(
        [BINARY], input=_make_stdin(RR_DATASET, ff),
        capture_output=True, text=True,
    )
    rows = defaultdict(list)
    for line in result.stdout.splitlines():
        if not line.startswith("ML_DATA"):
            continue
        parts = line.split(",", 6)
        if len(parts) < 5 or int(parts[2]) != 1:
            continue
        rows[int(parts[1])].append((float(parts[3]), float(parts[4])))
    return rows


def build_dataset():
    print(f"Dataset: {N_DATASET_RUNS} stschedule runs × {RR_DATASET} mutations …")
    seg_data = defaultdict(list)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for rows in ex.map(_run_dataset_once, range(N_DATASET_RUNS)):
            for sid, pairs in rows.items():
                seg_data[sid].extend(pairs)

    seg_ids  = sorted(seg_data)
    seg_arrs = [np.array(seg_data[sid]) for sid in seg_ids]   # each (M, 2)

    print(f"  Segments: {len(seg_ids)}")
    for sid, arr in zip(seg_ids, seg_arrs):
        print(f"  Seg {sid}: {len(arr):,} valid samples")

    counts   = [len(a) for a in seg_arrs]
    possible = int(np.prod(counts, dtype=np.float64))
    n_take   = min(N_SAMPLES, possible)
    print(f"  Possible combos: {possible:,}  →  sampling {n_take:,}")

    rng = np.random.default_rng(42)
    idx = np.stack([rng.integers(0, c, n_take) for c in counts], axis=1)
    idx = np.unique(idx, axis=0)
    while len(idx) < n_take:
        extra = np.stack([rng.integers(0, c, n_take - len(idx)) for c in counts], axis=1)
        idx   = np.unique(np.vstack([idx, extra]), axis=0)
    idx = idx[:n_take]

    total_e = sum(seg_arrs[i][idx[:, i], 0] for i in range(len(seg_arrs)))
    total_d = sum(seg_arrs[i][idx[:, i], 1] for i in range(len(seg_arrs)))
    total_e = total_e   # add leakage (mW·ns = pJ)

    dataset = np.stack([total_e, total_d], axis=1)   # (N, 2): energy_pJ (w/ leak), delay_ns
    print(f"  Final dataset: {dataset.shape[0]:,} rows")
    return dataset


# ── SA runner ──────────────────────────────────────────────────────────────────
def run_sa(rr, ff, cost_name):
    with tempfile.NamedTemporaryFile(suffix=".log", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        subprocess.run(
            [BINARY, tmp_path], input=_make_stdin(rr, ff),
            capture_output=True, text=True,
        )
        with open(tmp_path) as f:
            line = f.read().strip()
        if not line:
            return np.nan
        cols     = line.split()
        e_dyn    = float(cols[21])   # pJ dynamic energy
        delay_ns = float(cols[22])   # cycles = ns (tech=12, 1 GHz)
        e_total  = e_dyn
        if cost_name == "E":
            return e_total
        elif cost_name == "D":
            return delay_ns
        else:   # EDP
            return e_total * delay_ns
    finally:
        os.unlink(tmp_path)


# ── Plotting ───────────────────────────────────────────────────────────────────
BAR_LABELS  = ["SA-50", "SA-100", "SA-200", "Random", "Exhaustive"]
BAR_HATCHES = ["",      "///",    "xxx",    "...",     None        ]
BAR_COLORS  = ["white", "white",  "white",  "white",  "black"     ]

def plot_benchmark(cost_name, norm_dict, geomean_dict, cfg):
    n_bars   = len(BAR_LABELS)
    n_xticks = N_SEEDS + 1
    bar_w    = 0.14
    x        = np.arange(n_xticks)

    fig, ax = plt.subplots(figsize=(10, 4))

    all_heights = []
    for i, (key, hatch, color) in enumerate(zip(BAR_LABELS, BAR_HATCHES, BAR_COLORS)):
        heights = np.append(norm_dict[key], geomean_dict[key])
        all_heights.extend(heights)
        offsets = (i - n_bars / 2 + 0.5) * bar_w
        bars = ax.bar(
            x + offsets, heights, width=bar_w,
            color=color, edgecolor="black",
            hatch=hatch, label=key, linewidth=0.8,
        )
        for bar, h in zip(bars, heights):
            ax.text(
                bar.get_x() + bar.get_width() / 2, h,
                f"{h:.2f}",
                ha="center", va="bottom",
                fontsize=6, fontweight="bold", rotation=90,
            )

    # Extend y-axis top by 10% to ensure annotations don't clip
    ymax = max(all_heights)
    ax.set_ylim(0, ymax * 1.10)

    ax.axhline(1.0, color="black", linewidth=0.7, linestyle="dashed")
    ax.set_xticks(x)
    ax.set_xticklabels([f"S{i+1}" for i in range(N_SEEDS)] + ["GeoMean"])
    ax.set_ylabel(cfg["ylabel"], fontweight="bold")
    ax.set_title(f"ResNet-50  —  {cost_name}", fontweight="bold", pad=28)

    # Legend outside above the axes, below the title
    ax.legend(
        fontsize=9, ncol=n_bars,
        loc="lower left", bbox_to_anchor=(0, 1.01),
        borderaxespad=0, frameon=True,
    )

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, cfg["fname"])
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    dataset = build_dataset()
    energy  = dataset[:, 0]   # pJ
    delay   = dataset[:, 1]   # ns
    edp     = energy * delay  # pJ·ns

    metric_data = {"E": energy, "D": delay, "EDP": edp}

    for cost_name, cfg in COSTS.items():
        ff   = cfg["ff"]
        vals = metric_data[cost_name]

        exhaustive = float(vals.min())
        print(f"\n=== {cost_name} (ff={ff}) ===")
        print(f"  Exhaustive best: {exhaustive:.4e}")

        # ── Run SA (N_SEEDS × len(RR_LIST) runs in parallel) ──────────────────
        sa_raw = {rr: [] for rr in RR_LIST}
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            fut_map = {
                ex.submit(run_sa, rr, ff, cost_name): rr
                for rr in RR_LIST
                for _ in range(N_SEEDS)
            }
            for fut in as_completed(fut_map):
                rr = fut_map[fut]
                v  = fut.result()
                if not np.isnan(v):
                    sa_raw[rr].append(v)

        sa = {rr: np.array(sa_raw[rr][:N_SEEDS]) for rr in RR_LIST}

        # ── Random search: one sample per seed ────────────────────────────────
        rng    = np.random.default_rng(0)
        rand_v = vals[rng.integers(0, len(vals), size=N_SEEDS)]

        # ── Normalise to exhaustive (= 1.0) per seed ──────────────────────────
        norm   = {
            "SA-50":      sa[50]   / exhaustive,
            "SA-100":     sa[100]  / exhaustive,
            "SA-200":     sa[200]  / exhaustive,
            "Random":     rand_v   / exhaustive,
            "Exhaustive": np.ones(N_SEEDS),
        }

        # ── Geometric mean across seeds ────────────────────────────────────────
        geo = {k: float(np.exp(np.log(v[v > 0]).mean())) for k, v in norm.items()}

        for k in BAR_LABELS:
            print(f"  {k:12s}: {norm[k]}  geo={geo[k]:.3f}")

        plot_benchmark(cost_name, norm, geo, cfg)

    print("\nDone.")


if __name__ == "__main__":
    main()
