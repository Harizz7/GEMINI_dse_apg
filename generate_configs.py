"""
generate_configs.py
Writes configs.csv and configs.txt for the hardware sweep.

Currently generates 3 pilot configs (mentor-specified).
To add more configs later: append entries to CONFIGS list and re-run.
All downstream scripts (run_dataset_maker.py, .sh) adapt automatically
via configs.csv — no code changes needed when configs are added.

Usage:  python generate_configs.py
Output: vae_segment_data/configs.csv   — one row per hardware config
        vae_segment_data/configs.txt   — config indices for sbatch --array
"""

import csv
import os

OUT_DIR = "vae_segment_data"
os.makedirs(OUT_DIR, exist_ok=True)

# ─── Fixed for this training run ─────────────────────────────────────────────
TECH = "12"
PKG  = "SI"
IO   = "UCIe"
DDR  = "GDDR6X"

# ─── Pilot hardware configs (mentor-specified) ──────────────────────────────
#
#  To add configs later, just append more dicts to this list.
#  Every dict must have the 8 independent parameters; derived fields
#  (total_cores, chiplets, etc.) are computed automatically below.
#
#  Simulator stdin order (from main.cpp line 855):
#    tech mm nn xx yy ss bb rr ff xcut ycut pkg IO
#    _NoP_bw DDR_type _DRAM_bw _NoC_bw _mac_dim _ul3 total_tops
#
PILOT_CONFIGS = [
    # Config 0 — small edge-like
    {"xx": 4,  "xcut": 2,  "dram_bw": 128,  "ul3_per_core_kb": 256,
     "mac_dim": 512,   "noc_bw": 16,   "nop_bw": 32},

    # Config 1 — mid-range server
    {"xx": 6,  "xcut": 3,  "dram_bw": 256,  "ul3_per_core_kb": 512,
     "mac_dim": 512,   "noc_bw": 32,   "nop_bw": 64},

    # Config 2 — large datacenter
    {"xx": 8,  "xcut": 4,  "dram_bw": 512,  "ul3_per_core_kb": 1024,
     "mac_dim": 1024,  "noc_bw": 64,   "nop_bw": 128},
]


def build_config_row(config_id: int, c: dict) -> dict:
    """Expand independent params into the full row with derived fields."""
    xx   = c["xx"]
    xcut = c["xcut"]
    total_cores = xx * xx                    # square grid
    chiplets    = xcut * xcut                # square chiplet split
    return {
        "config_id":         config_id,
        "xx":                xx,
        "yy":                xx,             # always square
        "xcut":              xcut,
        "ycut":              xcut,           # always square
        "ss":                1,
        "dram_bw":           c["dram_bw"],
        "noc_bw":            c["noc_bw"],
        "nop_bw":            c["nop_bw"],
        "ddr":               DDR,
        "mac_dim":           c["mac_dim"],
        "ul3_per_core_kb":   c["ul3_per_core_kb"],
        "ul3_total_kb":      c["ul3_per_core_kb"] * total_cores,
        "total_cores":       total_cores,
        "chiplets":          chiplets,
        "cores_per_chiplet": total_cores // chiplets,
        "step":              xx // xcut,
    }


def main():
    rows = [build_config_row(i, c) for i, c in enumerate(PILOT_CONFIGS)]

    # ── Write configs.csv ─────────────────────────────────────────────────
    configs_csv = os.path.join(OUT_DIR, "configs.csv")
    fieldnames  = list(rows[0].keys())
    with open(configs_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    # ── Write configs.txt (one index per line, for sbatch --array) ────────
    configs_txt = os.path.join(OUT_DIR, "configs.txt")
    with open(configs_txt, "w") as f:
        for r in rows:
            f.write(f"{r['config_id']}\n")

    # ── Summary ───────────────────────────────────────────────────────────
    n = len(rows)
    print(f"Generated {n} configs")
    print(f"  {configs_csv}")
    print(f"  {configs_txt}")
    print()
    hdr = f"{'id':>3} {'xx':>3} {'xcut':>4} {'cores':>5} {'chips':>5} " \
          f"{'mac':>5} {'ul3KB':>6} {'dram':>5} {'noc':>4} {'nop':>4}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['config_id']:>3} {r['xx']:>3} {r['xcut']:>4} "
              f"{r['total_cores']:>5} {r['chiplets']:>5} "
              f"{r['mac_dim']:>5} {r['ul3_per_core_kb']:>6} "
              f"{r['dram_bw']:>5} {r['noc_bw']:>4} {r['nop_bw']:>4}")
    print()
    print(f"Submit with:  sbatch --array=0-{n-1} run_dataset_maker.sh")


if __name__ == "__main__":
    main()