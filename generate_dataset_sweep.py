"""
generate_dataset_sweep.py
Procedural Hardware Sweep with Segment-wise Capping and Manifest Generation
"""

import os
import csv
import subprocess
import random
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

# --- System Configuration ---
BINARY = "./build/stschedule"
BASE_DIR = "vae_segment_data"
MAX_WORKERS = 8

# --- Sweep & Sampling Controls ---
MAX_SWEEP_CONFIGS = 20      # Random HW configs to test per model
N_RUNS_PER_BATCH = 150      # Simulator calls per batch size
TARGET_CAP = 20000          # Maximum unique mappings to save per independent segment

# --- Fixed Simulator Parameters ---
TECH = "12"
MM, FF, RR = 0, 1, 50

# --- Workload Definitions ---
MODELS = {
    "resnet50": {"id": 2, "segments": 32},
    "gpt2_prefill": {"id": 16, "segments": 18},
    "gpt2_decode": {"id": 17, "segments": 18},
    "ires": {"id": 6, "segments": 10}
}
BATCHES = [8, 16, 32, 64]
CSV_COLS = ["seg_id", "hw_name", "x_hw", "energy_pJ", "latency_cycles", "T", "D", "P", "X", "A"]


def get_valid_cuts(dim):
    """Returns valid chiplet cuts that evenly divide the mesh grid."""
    return [i for i in range(1, dim + 1) if dim % i == 0]

def build_sweep_space():
    """Generates all mathematically valid hardware combinations."""
    grid_dims = [4, 6, 8]
    macdims = [512, 1024, 2048]
    ul3s = [256, 512, 1024, 2048]
    ddrs = ["GDDR6X", "HBM", "LPDDR5"]
    pkgs = ["SI", "FO", "OS"]
    ios = ["USR", "UCIe"]
    bw_mults = [0.5, 1.0, 2.0]

    valid_configs = []
    for xx in grid_dims:
        for yy in grid_dims:
            for xcut in get_valid_cuts(xx):
                for ycut in get_valid_cuts(yy):
                    for mac in macdims:
                        for ul3 in ul3s:
                            for ddr in ddrs:
                                for pkg in pkgs:
                                    for io in ios:
                                        for bw_mult in bw_mults:
                                            valid_configs.append({
                                                "xx": xx, "yy": yy, 
                                                "xcut": xcut, "ycut": ycut,
                                                "macdim": mac, "ul3": ul3, 
                                                "ddr": ddr, "pkg": pkg, 
                                                "io": io, "bw_mult": bw_mult,
                                                "ss": max(xx, yy)
                                            })
    return valid_configs

def get_tops_and_bw(hw):
    num_cores = hw["xx"] * hw["yy"]
    tops = 2 * num_cores * hw["macdim"] // 1024
    bw = int(round(hw["bw_mult"] * tops))
    return tops, bw

def make_params(model_int, batch, hw, bw):
    return (f"{TECH} {MM} {model_int} {hw['xx']} {hw['yy']} {hw['ss']} "
            f"{batch} {RR} {FF} {hw['xcut']} {hw['ycut']} {hw['pkg']} {hw['io']} "
            f"{bw} {hw['ddr']} {bw} {bw} {hw['macdim']} {hw['ul3']} 0")

def make_xhw(hw, bw):
    xx, yy, xcut, ycut = hw["xx"], hw["yy"], hw["xcut"], hw["ycut"]
    ul3, mac = hw["ul3"], hw["macdim"]
    
    pkg_map = {"SI": [1,0,0], "FO": [0,1,0], "OS": [0,0,1]}
    ddr_map = {"GDDR6X": [1,0,0], "HBM": [0,1,0], "LPDDR5": [0,0,1]}
    mac_map = {512: [1,0,0,0,0], 1024: [0,1,0,0,0], 2048: [0,0,1,0,0], 4096: [0,0,0,1,0], 8192: [0,0,0,0,1]}
    tech_map = {"7": [1,0], "12": [0,1]}
    io_map = {"XSR": [1,0,0], "USR": [0,1,0], "UCIe": [0,0,1]} 
    
    nums = [xx, yy, xcut, ycut, bw, bw, bw, ul3, mac,
            xx*yy, xcut*ycut, (xx*yy)//(xcut*ycut), xx//xcut, yy//ycut]
    cats = tech_map[TECH] + pkg_map[hw["pkg"]] + io_map[hw["io"]] + ddr_map[hw["ddr"]] + mac_map[mac]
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
    
    print("Building hardware sweep space...")
    full_space = build_sweep_space()
    print(f"Generated {len(full_space)} mathematically valid configurations.")
    
    # Randomly select the hardware configs to test across all models
    sweep_configs = random.sample(full_space, min(MAX_SWEEP_CONFIGS, len(full_space)))
    
    # --- SAVE HARDWARE MANIFEST ---
    manifest_path = os.path.join(BASE_DIR, "hardware_sweep_manifest.csv")
    print(f"Saving master hardware cheat sheet to {manifest_path}...\n")
    with open(manifest_path, "w", newline="") as f:
        headers = ["config_name"] + list(sweep_configs[0].keys())
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for i, hw in enumerate(sweep_configs):
            row_data = {"config_name": f"CONFIG_{i:03d}"}
            row_data.update(hw)
            writer.writerow(row_data)
    
    # --- MAIN GENERATION LOOP ---
    for model_name, model_info in MODELS.items():
        model_int = model_info["id"]
        expected_total_segs = model_info["segments"]
        
        model_dir = os.path.join(BASE_DIR, model_name)
        os.makedirs(model_dir, exist_ok=True)
        print(f"=======================================================")
        print(f"[MODEL] {model_name.upper()} (Expecting {expected_total_segs} segments)")
        print(f"=======================================================")

        for i, hw in enumerate(sweep_configs):
            hw_name = f"CONFIG_{i:03d}"
            csv_path = os.path.join(model_dir, f"{hw_name}.csv")
            
            tops, bw = get_tops_and_bw(hw)
            xhw_str = make_xhw(hw, bw)
            
            print(f"\n  └── {hw_name} | Grid: {hw['xx']}x{hw['yy']} | Cuts: {hw['xcut']}x{hw['ycut']} | MAC: {hw['macdim']} | SRAM: {hw['ul3']}KB | DDR: {hw['ddr']} | IO: {hw['io']}")
            
            # Dictionary of sets to cap unique mappings PER segment
            segment_tracker = defaultdict(set)
            
            for batch in BATCHES:
                params = make_params(model_int, batch, hw, bw)
                
                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                    futures = [pool.submit(run_once, params) for _ in range(N_RUNS_PER_BATCH)]
                    
                    for fut in as_completed(futures):
                        rows = parse_stdout(fut.result(), hw_name, xhw_str)
                        for r in rows:
                            sid = r["seg_id"]
                            # Cap independent segments to save RAM and Disk Space
                            if len(segment_tracker[sid]) < TARGET_CAP:
                                unique_sig = (r["T"], r["D"], r["P"])
                                if unique_sig not in segment_tracker[sid]:
                                    segment_tracker[sid].add(tuple(r.items()))

            # Flatten the capped tracking dictionaries back into rows
            final_capped_rows = []
            for sid, items in segment_tracker.items():
                for item in items:
                    final_capped_rows.append(dict(item))

            # --- Terminal Logging & Auditing ---
            generated_seg_ids = sorted(segment_tracker.keys())
            total_samples = sum(len(v) for v in segment_tracker.values())
            
            print(f"      Total unique valid mappings collected: {total_samples}")
            
            if not generated_seg_ids:
                print(f"      [CRITICAL WARNING] ZERO mappings found! Architecture rejected workload.")
            else:
                expected_segs = set(range(expected_total_segs))
                missing_segs = expected_segs - set(generated_seg_ids)

                if missing_segs:
                    print(f"      [CRITICAL WARNING] Missing Segments Detected: {missing_segs}")
                else:
                    print(f"      [OK] All {expected_total_segs} segments successfully mapped.")

                for sid in generated_seg_ids:
                    count = len(segment_tracker[sid])
                    status = "[CAPPED]" if count == TARGET_CAP else ""
                    print(f"        -> Seg {sid:02d}: {count} samples {status}")

            # Save to CSV
            if final_capped_rows:
                with open(csv_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=CSV_COLS)
                    writer.writeheader()
                    writer.writerows(final_capped_rows)

if __name__ == "__main__":
    main()