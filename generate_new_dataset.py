"""
generate_new_dataset.py

Orchestrates the GEMINI simulator for the LP-SPM VAE dataset.
- Loops through models, batches, and specific hardware configs.
- Natively calculates leakage energy using accurate SRAM interpolations.
- Samples N unique full-network mappings by combining valid segments.
- Saves structured CSVs in vae_training_data/model/batch/hw.csv
"""

import os
import csv
import subprocess
import math
import numpy as np
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

# ─── 1. SIMULATOR & SWEEP CONFIGURATION ───────────────────────────────────────
BINARY = "./build/stschedule"
BASE_DIR = "vae_training_data"

N_RUNS = 100           # stschedule invocations per config
N_SAMPLES = 4000       # unique full-network combinations to sample per config
MAX_WORKERS = 72        # Reduced to 4 to prevent Linux OOM Killer assassinations

# Fixed Parameters
TECH = "12"
MM = 0                 # PolarCore
IO = "UCIe"
FF = 1                 # E×T Cost
RR = 50                # SA rounds (used internally for baseline structure)

MODELS = {
    "resnet50": 2,
    "gpt2_prefill": 4, 
    "gpt2_decode": 5,
    "ires": 6
}
BATCHES = [8, 16, 32, 64]

HW_CONFIGS = {
    "HW1_Edge": {
        "xx": 4, "yy": 4, "macdim": 512, "bw": 32, "ul3": 256, 
        "ddr": "LPDDR5", "pkg": "OS", "xcut": 2, "ycut": 2, "ss": 2
    },
    "HW2_Mid": {
        "xx": 6, "yy": 6, "macdim": 1024, "bw": 64, "ul3": 512, 
        "ddr": "GDDR6X", "pkg": "FO", "xcut": 3, "ycut": 3, "ss": 3
    },
    "HW3_Cloud": {
        "xx": 8, "yy": 8, "macdim": 2048, "bw": 128, "ul3": 1024, 
        "ddr": "HBM", "pkg": "SI", "xcut": 4, "ycut": 4, "ss": 4
    }
}

# ─── 2. LEAKAGE MODEL ─────────────────────────────────────────────────────────
P_DYN_MAC_MW = 0.018 * (3.67 / 1.27) / 2.28 * 0.5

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
    if ul3_kb in SRAM_LEAK_TABLE:
        return SRAM_LEAK_TABLE[ul3_kb]
    keys = sorted(SRAM_LEAK_TABLE)
    for lo, hi in zip(keys, keys[1:]):
        if lo < ul3_kb < hi:
            t = (ul3_kb - lo) / (hi - lo)
            return SRAM_LEAK_TABLE[lo] + t * (SRAM_LEAK_TABLE[hi] - SRAM_LEAK_TABLE[lo])
    # Fallback for sizes like 64KB
    if ul3_kb < keys[0]:
        return SRAM_LEAK_TABLE[keys[0]] * (ul3_kb / keys[0])
    return SRAM_LEAK_TABLE[keys[-1]]

def leakage_pj(delay_ns: float, mac_dim: int, ul3_kb: int, num_cores: int) -> float:
    mac_leak   = P_DYN_MAC_MW * mac_dim * num_cores * delay_ns
    buf_leak   = (SRAM_LEAK_TABLE[42]          / 2.28) * num_cores * delay_ns
    ubuf_leak  = (_interp_sram_leak(ul3_kb)    / 2.28) * num_cores * delay_ns
    other_leak = (1500.0                       / 2.28) * delay_ns
    return mac_leak + buf_leak + ubuf_leak + other_leak

# ─── 3. FEATURE VECTOR GENERATION ─────────────────────────────────────────────
def generate_xhw_vector(hw: dict, tops: int, bw: int) -> str:
    num_cores = hw["xx"] * hw["yy"]
    num_vec = [
        hw["xx"]/16.0, hw["yy"]/16.0, hw["xcut"]/4.0, hw["ycut"]/4.0,
        np.log2(bw)/11.0, np.log2(bw)/8.0, np.log2(bw)/7.0, np.log2(hw["ul3"])/13.0,
        np.log2(hw["macdim"])/6.0, np.log2(num_cores)/8.0, 
        np.log2(hw["xcut"]*hw["ycut"]+1)/4.0, np.log2(num_cores/(hw["xcut"]*hw["ycut"]))/6.0,
        np.log2(tops)/15.0
    ]
    pkg_map = {"OS": [1,0,0], "FO": [0,1,0], "SI": [0,0,1]}
    ddr_map = {"LPDDR5": [1,0,0], "GDDR6X": [0,1,0], "HBM": [0,0,1]}
    cat_vec = [0, 1] + pkg_map[hw["pkg"]] + [0, 0, 1] + ddr_map[hw["ddr"]] + [1, 0]
    
    vec = [round(x, 4) for x in num_vec + cat_vec]
    return "[" + ";".join(map(str, vec)) + "]"

# ─── 4. SIMULATOR INTERFACE & PARSING ─────────────────────────────────────────
def _make_params(model_int: int, batch: int, hw: dict) -> str:
    bw = hw["bw"]
    return (
        f"{TECH} {MM} {model_int} {hw['xx']} {hw['yy']} {hw['ss']} {batch} {RR} {FF} "
        f"{hw['xcut']} {hw['ycut']} {hw['pkg']} {IO} "
        f"{bw} {hw['ddr']} {bw} {bw} {hw['macdim']} {hw['ul3']} 0"
    )

def _run_once(params: str) -> str:
    result = subprocess.run([BINARY], input=params, capture_output=True, text=True)
    return result.stdout

def _parse_stdout(stdout: str) -> List[Tuple]:
    rows = []
    for line in stdout.splitlines():
        if line.startswith("ML_DATA,"):
            parts = line.split(",", 9)
            if len(parts) >= 10 and parts[2] == "1":
                try:
                    seg_id  = int(parts[1])
                    energy  = float(parts[3])
                    time_ns = float(parts[4])
                    P, T, D, X, A = parts[5], parts[6], parts[7], parts[8], parts[9].rstrip()
                    rows.append((seg_id, energy, time_ns, P, T, D, X, A))
                except ValueError:
                    pass
    return rows

# ─── 5. SAMPLING LOGIC ────────────────────────────────────────────────────────
def _sample_unique(seg_data: dict, n: int) -> Tuple:
    seg_ids = sorted(seg_data)
    segs = [seg_data[k] for k in seg_ids]
    counts = [len(s["ET"]) for s in segs]
    nseg = len(segs)

    possible = 1
    for c in counts: possible *= c
    n_actual = min(n, possible)

    unique = np.empty((0, nseg), dtype=np.int64)
    while len(unique) < n_actual:
        needed = n_actual - len(unique)
        batch_size = max(int(needed * 1.2) + 100, needed)
        new_cols = [np.random.randint(0, c, batch_size) for c in counts]
        new_rows = np.column_stack(new_cols) if nseg > 1 else new_cols[0].reshape(-1, 1)
        unique = np.unique(np.vstack([unique, new_rows]), axis=0)
    unique = unique[:n_actual]

    total_energy = np.zeros(n_actual)
    total_time = np.zeros(n_actual)
    for i, seg in enumerate(segs):
        idx = unique[:, i]
        total_energy += seg["ET"][idx, 0]
        total_time += seg["ET"][idx, 1]

    comb_P, comb_T, comb_D, comb_X, comb_A = [], [], [], [], []
    for row_idx in range(n_actual):
        comb_P.append("|".join(segs[s]["P"][unique[row_idx, s]] for s in range(nseg)))
        comb_T.append("|".join(segs[s]["T"][unique[row_idx, s]] for s in range(nseg)))
        comb_D.append("|".join(segs[s]["D"][unique[row_idx, s]] for s in range(nseg)))
        comb_X.append("|".join(segs[s]["X"][unique[row_idx, s]] for s in range(nseg)))
        comb_A.append("|".join(segs[s]["A"][unique[row_idx, s]] for s in range(nseg)))

    return total_energy, total_time, comb_P, comb_T, comb_D, comb_X, comb_A

# ─── 6. MAIN ORCHESTRATOR ─────────────────────────────────────────────────────
def main():
    os.makedirs(BASE_DIR, exist_ok=True)
    
    CSV_COLS = [
        "Model", "Batch", "HW_Config", 
        "Energy_Dyn_pJ", "Energy_Leak_pJ", "Energy_Total_pJ", "Latency_ns", "Cost_EDP",
        "P_Placements", "T_Partitions", "D_DRAM", "X_Workload", "A_DAG", "X_HW"
    ]

    print("============================================================")
    print("Initiating LP-SPM VAE Master Data Generator")
    print("============================================================\n")

    for model_name, model_int in MODELS.items():
        for batch in BATCHES:
            dir_path = os.path.join(BASE_DIR, model_name, f"batch_{batch}")
            os.makedirs(dir_path, exist_ok=True)

            for hw_name, hw in HW_CONFIGS.items():
                csv_path = os.path.join(dir_path, f"{hw_name}.csv")
                
                num_cores = hw["xx"] * hw["yy"]
                tops = 2 * num_cores * hw["macdim"] // 1024
                bw = hw["bw"]
                
                print(f"[RUNNING] {model_name.upper()} | Batch: {batch:2d} | {hw_name} (TOPS:{tops}, BW:{bw}GB/s)")
                
                params = _make_params(model_int, batch, hw)
                xhw_str = generate_xhw_vector(hw, tops, bw)
                
                seg_ET = defaultdict(list)
                seg_P = defaultdict(list)
                seg_T = defaultdict(list)
                seg_D = defaultdict(list)
                seg_X = defaultdict(list)
                seg_A = defaultdict(list)

                with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
                    futures = [pool.submit(_run_once, params) for _ in range(N_RUNS)]
                    for fut in as_completed(futures):
                        rows = _parse_stdout(fut.result())
                        for seg_id, e, t, p, t_part, d, x, a in rows:
                            seg_ET[seg_id].append((e, t))
                            seg_P[seg_id].append(p)
                            seg_T[seg_id].append(t_part)
                            seg_D[seg_id].append(d)
                            seg_X[seg_id].append(x)
                            seg_A[seg_id].append(a)

                if not seg_ET:
                    print(f"  └── [!] No valid mappings found. Skipping.\n")
                    continue

                seg_data = {
                    k: {
                        "ET": np.array(seg_ET[k], dtype=np.float64),
                        "P": seg_P[k], "T": seg_T[k], "D": seg_D[k],
                        "X": seg_X[k], "A": seg_A[k]
                    } for k in seg_ET
                }

                total_avail = min(N_SAMPLES, math.prod([len(s["ET"]) for s in seg_data.values()]))
                energies, times, pls, pts, drms, wrks, dags = _sample_unique(seg_data, total_avail)

                with open(csv_path, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=CSV_COLS)
                    writer.writeheader()
                    
                    batch_rows = []
                    for e_dyn, t_ns, p, t, d, x, a in zip(energies, times, pls, pts, drms, wrks, dags):
                        leak_e = leakage_pj(t_ns, hw["macdim"], hw["ul3"], num_cores)
                        tot_e = e_dyn + leak_e
                        
                        batch_rows.append({
                            "Model": model_name, "Batch": batch, "HW_Config": hw_name,
                            "Energy_Dyn_pJ": round(e_dyn, 2), "Energy_Leak_pJ": round(leak_e, 2),
                            "Energy_Total_pJ": round(tot_e, 2), "Latency_ns": round(t_ns, 2),
                            "Cost_EDP": round(tot_e * t_ns, 2),
                            "P_Placements": p, "T_Partitions": t, "D_DRAM": d, 
                            "X_Workload": x, "A_DAG": a, "X_HW": xhw_str
                        })
                    writer.writerows(batch_rows)
                
                print(f"  └── [SAVED] {len(batch_rows)} unique combinations -> {csv_path}\n")

    print("============================================================")
    print("Dataset Generation Complete.")
    print("============================================================")

if __name__ == "__main__":
    main()