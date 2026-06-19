"""
run_dataset_maker.py
Runs the simulator for one hardware config (identified by CONFIG_ID)
across all models and batch sizes. Writes one CSV per (model, config).

Called by run_dataset_maker.sh with CONFIG_ID set from the sbatch array index.
Usage: python run_dataset_maker.py <config_id>
"""

import os
import sys
import csv
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

# ─── Paths ────────────────────────────────────────────────────────────────────
BINARY   = "./build/stschedule"
BASE_DIR = "vae_segment_data"

# ─── Sampling controls ────────────────────────────────────────────────────────
N_RUNS_PER_BATCH = 150       # simulator calls per (model, batch, config)
MAX_WORKERS      = 8         # parallel subprocess threads
TARGET_CAP       = 20000     # max unique mappings per segment per config

# ─── Fixed simulator params (not varied in this training run) ─────────────────
TECH = "12"
PKG  = "SI"
IO   = "UCIe"
DDR  = "GDDR6X"
MM   = 0         # PolarCore
FF   = 1         # EDP cost function
RR   = 50        # SA rounds (used by Random_search_SPM internally)

# ─── Workloads ────────────────────────────────────────────────────────────────
MODELS = {
    "resnet50":     {"id": 2},
    "gpt2_prefill": {"id": 16},
    "gpt2_decode":  {"id": 17},
    "ires":         {"id": 6},
}
BATCHES = [8, 16, 32, 64]

CSV_COLS = [
    "seg_id", "hw_name", "x_hw",
    "energy_pJ", "latency_cycles",
    "T", "D", "P", "X", "A",
]


# ─── Config loader ────────────────────────────────────────────────────────────

def load_config(config_id: int) -> dict:
    """Read one row from configs.csv by config_id."""
    configs_csv = os.path.join(BASE_DIR, "configs.csv")
    with open(configs_csv) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["config_id"]) == config_id:
                for k in ["xx", "yy", "xcut", "ycut", "ss",
                           "dram_bw", "noc_bw", "nop_bw",
                           "mac_dim", "ul3_per_core_kb", "ul3_total_kb",
                           "total_cores", "chiplets", "cores_per_chiplet",
                           "step"]:
                    row[k] = int(row[k])
                return row
    raise ValueError(f"config_id {config_id} not found in {configs_csv}")


# ─── x_hw feature vector (9-dim, all numerical) ──────────────────────────────

def make_xhw_str(hw: dict) -> str:
    """
    Builds the x_hw feature vector string logged to CSV.
    9 dims, all numerical, no one-hot:
      [0] xx              [1] xcut            [2] dram_bw
      [3] ul3_per_core    [4] mac_dim         [5] total_cores
      [6] chiplets        [7] noc_bw          [8] nop_bw
    """
    nums = [
        hw["xx"],                # [0]
        hw["xcut"],              # [1]
        hw["dram_bw"],           # [2]
        hw["ul3_per_core_kb"],   # [3]
        hw["mac_dim"],           # [4]
        hw["total_cores"],       # [5]
        hw["chiplets"],          # [6]
        hw["noc_bw"],            # [7]
        hw["nop_bw"],            # [8]
    ]
    assert len(nums) == 9, f"x_hw dim mismatch: {len(nums)}"
    return "[" + ";".join(str(v) for v in nums) + "]"


# ─── Simulator stdin builder ──────────────────────────────────────────────────

def make_sim_params(model_id: int, batch: int, hw: dict) -> str:
    """
    Builds the stdin parameter string for the simulator.

    main.cpp line 855 reads in THIS order:
      tech mm nn xx yy ss bb rr ff xcut ycut
      package_type IO_type
      _NoP_bw DDR_type _DRAM_bw _NoC_bw          <-- NOTE: NoP first, then DDR, then DRAM, then NoC
      _mac_dim _ul3 total_tops
    """
    return (
        f"{TECH} {MM} {model_id} "
        f"{hw['xx']} {hw['yy']} {hw['ss']} "
        f"{batch} {RR} {FF} "
        f"{hw['xcut']} {hw['ycut']} "
        f"{PKG} {IO} "
        f"{hw['nop_bw']} {DDR} {hw['dram_bw']} {hw['noc_bw']} "
        f"{hw['mac_dim']} {hw['ul3_per_core_kb']} 0"
    )


# ─── Simulator runner ─────────────────────────────────────────────────────────

def run_once(params: str) -> str:
    """Run one simulator invocation, return stdout."""
    r = subprocess.run(
        [BINARY], input=params, capture_output=True, text=True, timeout=300
    )
    return r.stdout


# ─── Parser ───────────────────────────────────────────────────────────────────

def parse_stdout(stdout: str, hw_name: str, xhw_str: str) -> list:
    """Extract valid ML_DATA rows from simulator stdout."""
    rows = []
    for line in stdout.splitlines():
        if not line.startswith("ML_DATA,"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10:
            continue
        # parts[2] = is_valid flag; skip invalid mappings
        if parts[2] != "1":
            continue
        try:
            rows.append({
                "seg_id":         int(parts[1]),
                "hw_name":        hw_name,
                "x_hw":           xhw_str,
                "energy_pJ":      float(parts[3]),
                "latency_cycles": float(parts[4]),
                "P":              parts[5],
                "T":              parts[6],
                "D":              parts[7],
                "X":              parts[8],
                "A":              parts[9].rstrip(),
            })
        except (ValueError, IndexError):
            pass
    return rows


# ─── Main per-config entry point ──────────────────────────────────────────────

def run_config(config_id: int):
    hw      = load_config(config_id)
    hw_name = f"CONFIG_{config_id:03d}"
    xhw_str = make_xhw_str(hw)

    # ── Print full hardware config to log ─────────────────────────────────
    print("=" * 72)
    print(f"CONFIG: {hw_name}")
    print(f"  xx={hw['xx']}  yy={hw['yy']}  xcut={hw['xcut']}  ycut={hw['ycut']}")
    print(f"  total_cores={hw['total_cores']}  chiplets={hw['chiplets']}  "
          f"cores/chiplet={hw['cores_per_chiplet']}  step={hw['step']}")
    print(f"  mac_dim={hw['mac_dim']}  ul3/core={hw['ul3_per_core_kb']}KB  "
          f"ul3_total={hw['ul3_total_kb']}KB")
    print(f"  dram_bw={hw['dram_bw']}GB/s  noc_bw={hw['noc_bw']}GB/s  "
          f"nop_bw={hw['nop_bw']}GB/s  ddr={hw['ddr']}")
    print(f"  x_hw = {xhw_str}")
    print(f"  models = {list(MODELS.keys())}")
    print(f"  batches = {BATCHES}")
    print(f"  runs/batch = {N_RUNS_PER_BATCH}  workers = {MAX_WORKERS}  "
          f"target_cap = {TARGET_CAP}")
    print("=" * 72)
    print()

    # Verify simulator binary exists
    if not os.path.isfile(BINARY):
        print(f"[FATAL] Binary not found: {BINARY}")
        sys.exit(1)

    # ── Verify stdin order with a dry-run log ─────────────────────────────
    sample_stdin = make_sim_params(model_id=2, batch=64, hw=hw)
    print(f"  Sample stdin (resnet50, batch=64):")
    print(f"    {sample_stdin}")
    print(f"  Expected order: tech mm nn xx yy ss bb rr ff xcut ycut "
          f"pkg IO nop_bw ddr dram_bw noc_bw mac_dim ul3 tops")
    print()

    for model_name, model_info in MODELS.items():
        model_id = model_info["id"]
        out_dir  = os.path.join(BASE_DIR, model_name)
        os.makedirs(out_dir, exist_ok=True)
        csv_path = os.path.join(out_dir, f"{hw_name}.csv")

        seen_keys    = defaultdict(set)    # seg_id -> set of (T, D, P) for dedup
        segment_rows = defaultdict(list)   # seg_id -> list of row dicts
        total_valid  = 0
        total_invalid = 0
        total_runs   = 0

        print(f"  [{model_name}] model_id={model_id}")

        for batch in BATCHES:
            params = make_sim_params(model_id, batch, hw)
            batch_valid   = 0
            batch_invalid = 0
            batch_dupes   = 0

            with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                futures = [
                    pool.submit(run_once, params)
                    for _ in range(N_RUNS_PER_BATCH)
                ]
                for fut in as_completed(futures):
                    total_runs += 1
                    try:
                        stdout = fut.result()
                    except Exception as e:
                        print(f"    [WARN] Run failed: {e}")
                        continue

                    # Count invalids from raw output
                    for line in stdout.splitlines():
                        if line.startswith("ML_DATA,"):
                            parts = line.split(",", 3)
                            if len(parts) >= 3:
                                if parts[2] == "1":
                                    batch_valid += 1
                                else:
                                    batch_invalid += 1

                    for r in parse_stdout(stdout, hw_name, xhw_str):
                        sid = r["seg_id"]
                        if len(segment_rows[sid]) >= TARGET_CAP:
                            continue
                        key = (r["T"], r["D"], r["P"])
                        if key in seen_keys[sid]:
                            batch_dupes += 1
                            continue
                        seen_keys[sid].add(key)
                        segment_rows[sid].append(r)

            total_valid   += batch_valid
            total_invalid += batch_invalid
            unique_this_batch = sum(
                len(v) for v in segment_rows.values()
            )  # running total, not per-batch

            print(f"    batch={batch:>3}: "
                  f"valid={batch_valid}  invalid={batch_invalid}  "
                  f"dupes_skipped={batch_dupes}  "
                  f"unique_so_far={unique_this_batch}")

        # ── Per-model audit ───────────────────────────────────────────────
        found_segs = sorted(segment_rows.keys())
        total_rows = sum(len(v) for v in segment_rows.values())
        validity_rate = (total_valid / max(total_valid + total_invalid, 1)) * 100

        print()
        if not found_segs:
            print(f"    [CRITICAL] Zero valid mappings across all batches!")
            print(f"    This hardware config likely cannot run {model_name}.")
            print(f"    Total runs: {total_runs}  "
                  f"valid: {total_valid}  invalid: {total_invalid}")
            print()
            continue

        print(f"    SUMMARY: {total_rows} unique rows | "
              f"{len(found_segs)} segments | "
              f"validity={validity_rate:.1f}% | "
              f"runs={total_runs}")
        print(f"    Segments found: {found_segs}")

        # Per-segment breakdown
        capped_count = 0
        for sid in found_segs:
            count  = len(segment_rows[sid])
            capped = count >= TARGET_CAP
            if capped:
                capped_count += 1
            tag = " [CAPPED]" if capped else ""
            print(f"      seg {sid:>2d}: {count:>6d} unique mappings{tag}")

        if capped_count > 0:
            print(f"    Note: {capped_count} segment(s) hit the {TARGET_CAP} cap")

        # ── Check for segments that might be missing ──────────────────────
        if len(found_segs) >= 2:
            max_seg = max(found_segs)
            expected_all = set(range(max_seg + 1))
            missing = expected_all - set(found_segs)
            if missing:
                print(f"    [WARNING] Missing segment IDs (gap in 0..{max_seg}): "
                      f"{sorted(missing)}")
                print(f"    These segments never produced a valid mapping "
                      f"across any batch size.")
                print(f"    Likely cause: buffer overflow (UL3 too small for "
                      f"the layers in these segments)")
            else:
                print(f"    All segment IDs 0..{max_seg} present — no gaps")

        # ── Write CSV ─────────────────────────────────────────────────────
        all_rows = [r for sid in found_segs for r in segment_rows[sid]]
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLS)
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"    Written: {csv_path}")
        print()

    print("=" * 72)
    print(f"CONFIG {hw_name} DONE")
    print("=" * 72)


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python run_dataset_maker.py <config_id>")
        sys.exit(1)
    run_config(int(sys.argv[1]))