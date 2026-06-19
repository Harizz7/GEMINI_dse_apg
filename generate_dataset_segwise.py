"""
generate_dataset_segwise.py
One row per segment per valid mapping sample.
Columns: seg_id, hw_name, x_hw, energy_pJ, latency_cycles, T, D, P, X, A
"""

import os, csv, subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

BINARY = "./build/stschedule"
BASE_DIR = "vae_segment_data"

# Sampling Controls
N_RUNS_PER_BATCH = 100  # Number of simulator calls per batch size
TARGET_UNIQUE_MAPPINGS = 4000 # Your desired target per config
MAX_WORKERS = 8

TECH = "12"
MM, IO, FF, RR = 0, "UCIe", 1, 50

MODELS = {
    "resnet50": 2,
    "gpt2_prefill": 16,
    "gpt2_decode": 17,
    "ires": 6
}
BATCHES = [8, 16, 32, 64]

# Swapped hardcoded 'bw' for 'bw_mult' (0.5, 1.0, 2.0)
# Renamed to Low, Mid, High
HW_CONFIGS = {
    "HW1_Low":  {"xx":4, "yy":4, "macdim":512,  "bw_mult":0.5, "ul3":256,  "ddr":"LPDDR5", "pkg":"OS", "xcut":2, "ycut":2, "ss":2},
    "HW2_Mid":  {"xx":6, "yy":6, "macdim":1024, "bw_mult":1.0, "ul3":512,  "ddr":"GDDR6X", "pkg":"FO", "xcut":3, "ycut":3, "ss":3},
    "HW3_High": {"xx":8, "yy":8, "macdim":2048, "bw_mult":2.0, "ul3":1024, "ddr":"HBM",    "pkg":"SI", "xcut":4, "ycut":4, "ss":4},
}

# Enforced T, D, P ordering
CSV_COLS = ["seg_id", "hw_name", "x_hw",
            "energy_pJ", "latency_cycles",
            "T", "D", "P", "X", "A"]

def get_tops_and_bw(hw):
    num_cores = hw["xx"] * hw["yy"]
    tops = 2 * num_cores * hw["macdim"] // 1024
    bw = int(round(hw["bw_mult"] * tops))
    return tops, bw

def make_params(model_int, batch, hw, bw):
    return (f"{TECH} {MM} {model_int} {hw['xx']} {hw['yy']} {hw['ss']} "
            f"{batch} {RR} {FF} {hw['xcut']} {hw['ycut']} {hw['pkg']} {IO} "
            f"{bw} {hw['ddr']} {bw} {bw} {hw['macdim']} {hw['ul3']} 0")

def make_xhw(hw, bw):
    xx, yy = hw["xx"], hw["yy"]
    xcut, ycut = hw["xcut"], hw["ycut"]
    ul3, mac = hw["ul3"], hw["macdim"]
    pkg_map = {"SI":[1,0,0], "FO":[0,1,0], "OS":[0,0,1]}
    ddr_map = {"GDDR6X":[1,0,0], "HBM":[0,1,0], "LPDDR5":[0,0,1]}
    mac_map = {512:[1,0,0,0,0], 1024:[0,1,0,0,0], 2048:[0,0,1,0,0],
               4096:[0,0,0,1,0], 8192:[0,0,0,0,1]}
    tech_map = {"7":[1,0], "12":[0,1]}
    
    nums = [xx, yy, xcut, ycut, bw, bw, bw, ul3, mac,
            xx*yy, xcut*ycut, (xx*yy)//(xcut*ycut),
            xx//xcut, yy//ycut]
    cats = tech_map[TECH] + pkg_map[hw["pkg"]] + [0,0] + ddr_map[hw["ddr"]] + mac_map[mac]
    return "[" + ";".join(str(v) for v in nums + cats) + "]"

def run_once(params):
    r = subprocess.run([BINARY], input=params, capture_output=True, text=True)
    return r.stdout

def parse_stdout(stdout, hw_name, xhw_str):
    rows = []
    for line in stdout.splitlines():
        if not line.startswith("ML_DATA,"):
            continue
        parts = line.split(",", 9)
        if len(parts) < 10 or parts[2] != "1":
            continue
        try:
            # Note: C++ stdout order is P (5), T (6), D (7). 
            # We map them to our variables here to fix the CSV order downstream.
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
        except ValueError:
            pass
    return rows

def main():
    os.makedirs(BASE_DIR, exist_ok=True)
    print(f"=== Starting Segment-Wise Generation (Target: {TARGET_UNIQUE_MAPPINGS} unique per config) ===")

    for model_name, model_int in MODELS.items():
        # Create subfolder for the model
        model_dir = os.path.join(BASE_DIR, model_name)
        os.makedirs(model_dir, exist_ok=True)
        print(f"\n[MODEL] {model_name.upper()}")

        for hw_name, hw in HW_CONFIGS.items():
            csv_path = os.path.join(model_dir, f"{hw_name}.csv")
            tops, bw = get_tops_and_bw(hw)
            xhw_str = make_xhw(hw, bw)
            
            print(f"  └── {hw_name} (TOPS: {tops}, BW: {bw} GB/s)")
            
            all_rows = []
            
            # Loop through batches to accumulate data
            for batch in BATCHES:
                params = make_params(model_int, batch, hw, bw)
                
                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                    futures = [pool.submit(run_once, params) for _ in range(N_RUNS_PER_BATCH)]
                    for fut in as_completed(futures):
                        all_rows.extend(parse_stdout(fut.result(), hw_name, xhw_str))

            # Deduplication
            seen = set()
            deduped = []
            for r in all_rows:
                # A mapping is unique if the tiling (T) and placement (P) combination is unique
                key = (r["seg_id"], r["T"], r["P"]) 
                if key not in seen:
                    seen.add(key)
                    deduped.append(r)

            # --- Terminal Logging & Checks ---
            counts = Counter(r["seg_id"] for r in deduped)
            generated_seg_ids = sorted(counts.keys())
            
            # Identify missing segments (assuming segments should be continuous from 0 to max_generated)
            if generated_seg_ids:
                max_seg = max(generated_seg_ids)
                expected_segs = set(range(max_seg + 1))
                missing_segs = expected_segs - set(generated_seg_ids)
            else:
                missing_segs = set()

            print(f"      Total unique valid mappings found: {len(deduped)}")
            if len(deduped) < TARGET_UNIQUE_MAPPINGS:
                print(f"      [WARNING] Fell short of {TARGET_UNIQUE_MAPPINGS} target. Consider increasing N_RUNS_PER_BATCH.")
                
            if missing_segs:
                print(f"      [CRITICAL WARNING] Missing Segments detected: {missing_segs}")
            else:
                print(f"      [OK] All segments from 0 to {max_seg} successfully generated.")

            for sid in generated_seg_ids:
                print(f"        -> Seg {sid}: {counts[sid]} samples")

            # Write to CSV in the required T, D, P order
            with open(csv_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLS)
                writer.writeheader()
                writer.writerows(deduped)

if __name__ == "__main__":
    main()