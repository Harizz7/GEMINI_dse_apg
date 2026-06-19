#!/usr/bin/env python3
"""
inspect_dataset.py

Shows two randomly chosen segments from the v6 balanced 200k training set:
  - Raw structure of T, D, P as fed to the model (padded arrays, masks)
  - Spread statistics for T, D, P across all 200k training samples

Usage: python3 inspect_dataset.py [--seed N]
"""
import numpy as np, argparse, sys
from collections import Counter

CACHE = "spm_cache/v6_balanced_250k/train/_record.npy"

def fmt_row(arr, mask=None, width=8, fmt=".4f"):
    """Format a 1D or 2D array row by row, greying out padding."""
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    lines = []
    for i, row in enumerate(arr):
        is_pad = (mask is not None) and (not mask[i])
        vals = "  ".join(f"{v:{fmt}}" for v in row)
        tag = "  [PAD]" if is_pad else ""
        lines.append(f"  row {i:2d}: [{vals}]{tag}")
    return "\n".join(lines)


def show_segment(rec, idx, label):
    NL = int(rec['N_L'])
    NC = int(rec['N_C'])

    T  = np.array(rec['T'],     dtype=np.float32)   # [32, 4]  normalized [0,1]
    Dr = np.array(rec['D_raw'], dtype=np.int8)       # [32, 3]  raw ints -2..3
    ln = np.array(rec['layerno'], dtype=np.int8)     # [64]     layer index per core
    P  = np.array(rec['P'],     dtype=np.float32)    # [64, 2]  normalized (layerno, partition)
    df = np.array(rec['dfree'], dtype=bool)          # [32, 3]  which D slots are free

    layer_mask = np.arange(32) < NL   # [32] bool
    core_mask  = np.arange(64) < NC   # [64] bool

    print(f"\n{'='*70}")
    print(f"Sample index {idx}  —  {label}")
    print(f"  NL={NL}  NC={NC}")
    print(f"  e_norm={float(rec['e_norm']):.4f}  d_norm={float(rec['d_norm']):.4f}")

    # ── T ─────────────────────────────────────────────────────────────────────
    print(f"\nT  [NL, 4]  normalized (batch/BS, C_out/C_out_max, H/H_max, W/W_max)")
    print(f"  Columns: [batch_part, C_out_part, H_part, W_part]")
    for l in range(NL):
        b, c, h, w = T[l]
        print(f"  layer {l:2d}: [{b:.4f}  {c:.4f}  {h:.4f}  {w:.4f}]  "
              f"product={b*c*h*w:.6f}")
    if NL < 32:
        print(f"  rows {NL}..31: [PAD]")

    # ── D ─────────────────────────────────────────────────────────────────────
    print(f"\nD  [NL, 3]  raw integers in {{-2,-1,0,1,2,3}}")
    print(f"  Columns: [ifmap_src, weight_src, ofmap_src]")
    print(f"  -2=must_local, -1=prefer_local, 0=neutral, 1=prefer_dram, 2=must_dram, 3=force_dram")
    print(f"  dfree mask (which slots the model is asked to predict):")
    for l in range(NL):
        free_str = ["ifmap" if df[l,0] else "     ",
                    "wgt"   if df[l,1] else "   ",
                    "ofmap" if df[l,2] else "     "]
        print(f"  layer {l:2d}: D_raw=[{Dr[l,0]:2d}, {Dr[l,1]:2d}, {Dr[l,2]:2d}]  "
              f"free=[{', '.join(free_str)}]")
    if NL < 32:
        print(f"  rows {NL}..31: [PAD]")

    # ── P ─────────────────────────────────────────────────────────────────────
    print(f"\nP  [NC, 2]  stored in cache (normalized layerno, normalized partition_id)")
    print(f"  layerno[] [NC] int — which local layer (0..NL-1) each core is assigned to")
    print(f"  (this is what the model trains on — the CE target per core)")

    # group cores by layer
    layer_cores = {l: [] for l in range(NL)}
    for c in range(NC):
        l = int(ln[c])
        pid_norm = float(P[c, 1])
        layer_cores[l].append((c, pid_norm))

    for l in range(NL):
        cores = layer_cores[l]
        core_ids = [c for c, _ in cores]
        print(f"  layer {l:2d}: {len(cores):2d} cores  core_ids={core_ids}")

    print(f"\n  layerno array (int, CE target for decoder):")
    print(f"  {ln[:NC].tolist()}")

    print(f"\n  P[:,0] normalized layerno (what encoder sees alongside pos_i):")
    print(f"  {[round(float(P[c,0]),3) for c in range(NC)]}")


def spread_stats(records):
    print(f"\n{'='*70}")
    print(f"SPREAD STATISTICS — {len(records):,} training samples")
    print(f"{'='*70}")

    nl_arr = np.array(records['N_L'], dtype=int)
    nc_arr = np.array(records['N_C'], dtype=int)

    # ── NL / NC distribution ──────────────────────────────────────────────────
    print(f"\nNL distribution: {dict(sorted(Counter(nl_arr).items()))}")
    print(f"NC distribution: {dict(sorted(Counter(nc_arr).items()))}")

    # ── T spread ─────────────────────────────────────────────────────────────
    print(f"\nT spread (valid rows only, all {len(records):,} samples):")
    T_all = np.array(records['T'], dtype=np.float32)  # [N, 32, 4]
    col_names = ['batch_part', 'C_out_part', 'H_part', 'W_part']
    for col, name in enumerate(col_names):
        vals = []
        for i in range(len(records)):
            nli = int(nl_arr[i])
            vals.extend(T_all[i, :nli, col].tolist())
        vals = np.array(vals, np.float32)
        zeros = (vals == 0).mean() * 100
        ones  = (vals == 1).mean() * 100
        print(f"  T[{name:12s}]  mean={vals.mean():.3f}  std={vals.std():.3f}  "
              f"min={vals.min():.4f}  max={vals.max():.4f}  "
              f"=0: {zeros:.1f}%  =1: {ones:.1f}%")

    # ── D spread ─────────────────────────────────────────────────────────────
    print(f"\nD spread (free+valid slots only):")
    D_all    = np.array(records['D_raw'], dtype=np.int8)   # [N, 32, 3]
    dfree    = np.array(records['dfree'], dtype=bool)       # [N, 32, 3]
    slot_names = ['ifmap_src', 'weight_src', 'ofmap_src']
    all_free_vals = []
    for slot, sname in enumerate(slot_names):
        vals = []
        for i in range(len(records)):
            nli = int(nl_arr[i])
            for l in range(nli):
                if dfree[i, l, slot]:
                    vals.append(int(D_all[i, l, slot]))
        c = Counter(vals)
        total = sum(c.values())
        dist  = {k: f"{c.get(k,0)/total*100:.1f}%" for k in range(-2, 4)}
        print(f"  D[{sname:11s}]  n={total:,}  dist={dist}")
        all_free_vals.extend(vals)
    c = Counter(all_free_vals)
    total = sum(c.values())
    print(f"  D[all_free   ]  n={total:,}  "
          f"dist={ {k: f'{c.get(k,0)/total*100:.1f}%' for k in range(-2,4)} }")

    # ── P spread ─────────────────────────────────────────────────────────────
    print(f"\nP spread (valid cores, multi-layer samples only):")
    ln_all = np.array(records['layerno'], dtype=np.int8)  # [N, 64]
    cores_per_layer = []
    layer_frac = []  # fraction of NC that each layer gets
    for i in range(len(records)):
        nli, nci = int(nl_arr[i]), int(nc_arr[i])
        if nli < 2: continue
        for l in range(nli):
            cnt = int((ln_all[i, :nci] == l).sum())
            cores_per_layer.append(cnt)
            layer_frac.append(cnt / nci)

    cpl = np.array(cores_per_layer)
    lf  = np.array(layer_frac)
    print(f"  cores_per_layer:  mean={cpl.mean():.2f}  std={cpl.std():.2f}  "
          f"min={cpl.min()}  P25={int(np.percentile(cpl,25))}  "
          f"P50={int(np.percentile(cpl,50))}  P75={int(np.percentile(cpl,75))}  "
          f"P95={int(np.percentile(cpl,95))}  max={cpl.max()}")
    print(f"  layer_frac(=cores/NC): mean={lf.mean():.3f}  std={lf.std():.3f}  "
          f"min={lf.min():.3f}  max={lf.max():.3f}")

    # cores per layer broken down by NC
    print(f"\n  cores_per_layer by NC value:")
    for nc_val in sorted(set(nc_arr)):
        idx = np.where((nc_arr >= 2))[0]  # multi-layer only
        cpl_nc = []
        for i in idx:
            if int(nc_arr[i]) != nc_val: continue
            nli, nci = int(nl_arr[i]), int(nc_arr[i])
            for l in range(nli):
                cpl_nc.append(int((ln_all[i, :nci] == l).sum()))
        if not cpl_nc: continue
        a = np.array(cpl_nc)
        print(f"    NC={nc_val:2d}: mean={a.mean():.1f}  std={a.std():.1f}  "
              f"P50={int(np.percentile(a,50))}  P95={int(np.percentile(a,95))}  max={a.max()}")

    # P normalized value spread (what encoder actually sees)
    print(f"\n  P[:,0] layerno_norm (encoder input, =layerno/(NL-1)):")
    P_all = np.array(records['P'], dtype=np.float32)  # [N, 64, 2]
    pn_vals = []
    for i in range(len(records)):
        nci = int(nc_arr[i])
        pn_vals.extend(P_all[i, :nci, 0].tolist())
    pn = np.array(pn_vals)
    print(f"    mean={pn.mean():.3f}  std={pn.std():.3f}  "
          f"min={pn.min():.3f}  max={pn.max():.3f}")
    # bucket distribution
    buckets = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.01]
    for lo, hi in zip(buckets, buckets[1:]):
        n = ((pn >= lo) & (pn < hi)).sum()
        print(f"    [{lo:.2f},{hi:.2f}): {n:8,}  ({100*n/len(pn):.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache", type=str, default=CACHE)
    args = parser.parse_args()

    print(f"Loading {args.cache} ...")
    records = np.load(args.cache, mmap_mode="r")
    print(f"Loaded {len(records):,} samples")

    rng = np.random.default_rng(args.seed)

    # pick one NL=1 and one multi-layer sample to show contrast
    nl_arr = np.array(records['N_L'], dtype=int)
    multi_idx = np.where(nl_arr >= 3)[0]
    single_idx = np.where(nl_arr == 1)[0]

    i1 = int(rng.choice(single_idx))
    i2 = int(rng.choice(multi_idx))

    show_segment(records[i1], i1, "NL=1 (single-layer segment)")
    show_segment(records[i2], i2, f"NL={int(records[i2]['N_L'])} (multi-layer segment)")

    spread_stats(records)
