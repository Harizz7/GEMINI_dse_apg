#!/usr/bin/env python3
"""
build_cache.py
Pre-builds the packed-array dataset cache (spm_cache/) without running training.

MEMORY-SAFE: streams CSV rows directly into pre-allocated memory-mapped .npy
files. Peak RAM stays under ~1GB regardless of dataset size.

ADAPTED TO REAL DATA FORMAT (v2):
  - X field has 11 raw columns per layer: [type, C_in, C_out, H_out, W_out,
    kR, kS, sH, sW, ?, ?]. First 9 confirmed against known ResNet50 shapes.
    Cols 9,10 are currently unused (unknown semantics).
  - The full 24-dim spec feature vector (matching CONFIG["x_dim"]=24, no
    architecture change needed) is RECONSTRUCTED from these 9 raw columns
    plus the adjacency matrix A:
      MAC_count, ifmap/ofmap/weight_bytes  <- computed from C_in/C_out/k/H/W
      has_weights                          <- type in {Conv,GroupConv,FC}
      external_ifmap                       <- in-degree(A) == 0
      to_dram                              <- out-degree(A) == 0
      rel_compute                          <- MAC_l / sum(MAC)
  - T/D/X/P entries are NOT guaranteed to appear in lid order in the CSV
    (observed D="[1->...;0->...]"). All entries are parsed into {lid: vals}
    dicts and reassembled in lid order 0..N-1. Rows with non-contiguous lids
    are skipped (and counted).

Usage: python build_cache.py
"""
import glob, random, csv, os, json, time, math
import numpy as np

MAX_NL = 32   # max layers per segment. Measured distribution: {1,2,5,14,32}.
              # 12 would cover 91.67% (drops gpt2_decode's 32-layer segments
              # entirely); 32 covers 100% at ~2.7x cache size (~31GB vs 11GB
              # for 9.2M train rows) -- trivial cost, captures everything.
MAX_NC = 64   # max cores (= 8x8 grid, the largest in your configs)

CACHE_ROOT = "spm_cache_v7"


# ── CSV field parsers ─────────────────────────────────────────────────────────
def _strip(s): return s.strip().strip("[]")

def parse_indexed(s):
    """'1->-1:0:3;0->2:-2:-1' -> {1:[-1.,0.,3.], 0:[2.,-2.,-1.]}"""
    d = {}
    for e in _strip(s).split(";"):
        if not e: continue
        lid, v = e.split("->")
        d[int(lid)] = [float(x) for x in v.split(":")]
    return d

def parse_A(s):
    edges = []
    for e in _strip(s).split(";"):
        if not e: continue
        src, dst = e.split("->"); edges.append((int(src), int(dst)))
    return edges

def parse_xhw(s):
    return [float(v) for v in _strip(s).split(";")]


def parse_segment(row, max_NL, max_NC):
    """
    Parses one CSV row's T/D/X/P/A fields.

    KEY INSIGHT: lids in T/D/X are GLOBAL network layer indices (e.g. a
    segment may have keys {7,8,9,10,11,12}), not local 0..N_L-1. We sort by
    global lid to get local order, then remap A's edges and P's layerno
    (which may use global lids OR already-local indices) accordingly.

    Returns: T_raw[N_L,4], D_raw[N_L,3], X_raw9[N_L,9], P_raw[N_C,2], A[N_L,N_L], N_L, N_C
    Raises ValueError with a descriptive message if the row is malformed/oversized.
    """
    T_d = parse_indexed(row["T"])
    D_d = parse_indexed(row["D"])
    X_d = parse_indexed(row["X"])
    P_d = parse_indexed(row["P"])

    global_lids = sorted(T_d.keys())
    N_L = len(global_lids)

    if not set(global_lids) <= set(D_d.keys()):
        raise ValueError(f"D missing keys: need {set(global_lids)} <= D={set(D_d.keys())}")
    if set(X_d.keys()) != set(global_lids):
        raise ValueError(f"T/X key mismatch: T={set(global_lids)} X={set(X_d.keys())}")

    core_ids = sorted(P_d.keys())
    N_C = len(core_ids)

    if N_L > max_NL or N_C > max_NC:
        raise ValueError(f"oversized: N_L={N_L} N_C={N_C}")

    lid_to_local = {g: i for i, g in enumerate(global_lids)}

    T_raw  = np.array([T_d[g] for g in global_lids], dtype=np.float32)
    D_raw  = np.array([D_d[g] for g in global_lids], dtype=np.float32)
    X_raw9 = np.array([X_d[g][:9] for g in global_lids], dtype=np.float32)
    P_raw  = np.array([P_d[c]   for c in core_ids],   dtype=np.float32)

    # P's layerno: either global lids (remap) or already-local 0..N_L-1 (leave as-is)
    layerno_vals = set(int(v) for v in P_raw[:, 0])
    if layerno_vals <= set(global_lids):
        P_raw[:, 0] = [lid_to_local[int(g)] for g in P_raw[:, 0]]
    elif layerno_vals <= set(range(N_L)):
        pass
    else:
        raise ValueError(f"P layerno {layerno_vals} matches neither global_lids "
                        f"{set(global_lids)} nor local range(0,{N_L})")

    # A edges: primary = global-lid remap; fallback = already-local indices
    edges = parse_A(row["A"])
    A = np.zeros((N_L, N_L), dtype=np.float32)
    mapped = 0
    for s, d in edges:
        if s in lid_to_local and d in lid_to_local:
            A[lid_to_local[s], lid_to_local[d]] = 1
            mapped += 1
    if mapped == 0 and len(edges) > 0:
        for s, d in edges:
            if 0 <= s < N_L and 0 <= d < N_L:
                A[s, d] = 1

    return T_raw, D_raw.astype(np.int32), X_raw9, P_raw.astype(np.int32), A, N_L, N_C


# ── X feature reconstruction (11 raw cols -> 24-dim spec feature vector) ──────
def expand_X(X_raw9, A, N_L):
    """
    X_raw9: [N_L,9] = [type, C_in, C_out, H_out, W_out, kR, kS, sH, sW]
    A:      [N_L,N_L] directed adjacency, A[l',l]=1 means l' feeds l
    Returns: X24 [N_L,24] matching spec section 2.4 column layout,
             has_weights [N_L], external_ifmap [N_L]  (also needed for d_free_mask)
    """
    type_col = X_raw9[:, 0].astype(int)
    C_in, C_out, H_out, W_out, kR, kS, sH, sW = (X_raw9[:, i] for i in range(1, 9))

    # Approximate input spatial dims from output dims + kernel/stride
    # (H_out-1)*sH + kR  --  matches real ResNet50 dims to ~1-2%
    H_in = (H_out - 1) * sH + kR
    W_in = (W_out - 1) * sW + kS

    has_weights = np.isin(type_col, [0, 1, 2]).astype(np.float32)  # Conv, GroupConv, FC
    MAC          = C_in * C_out * kR * kS * H_out * W_out
    ifmap_bytes  = C_in * H_in * W_in * 2
    ofmap_bytes  = C_out * H_out * W_out * 2
    weight_bytes = has_weights * (C_in * C_out * kR * kS * 2)

    indeg  = A.sum(axis=0)[:N_L]   # incoming edges per layer
    outdeg = A.sum(axis=1)[:N_L]   # outgoing edges per layer
    external_ifmap = (indeg == 0).astype(np.float32)
    to_dram        = (outdeg == 0).astype(np.float32)

    mac_sum = MAC.sum()
    rel_compute = MAC / mac_sum if mac_sum > 0 else np.zeros_like(MAC)

    type_onehot = np.zeros((N_L, 7), np.float32)
    for i, t in enumerate(type_col):
        if 0 <= t < 7:
            type_onehot[i, t] = 1

    X24 = np.concatenate([
        type_onehot,                                                    # [0:7]
        C_in[:,None], H_in[:,None], W_in[:,None],                       # [7:10]
        C_out[:,None], H_out[:,None], W_out[:,None],                    # [10:13]
        kR[:,None], kS[:,None], sH[:,None],                             # [13:16] stride=sH
        MAC[:,None], ifmap_bytes[:,None], ofmap_bytes[:,None],
        weight_bytes[:,None],                                           # [16:20]
        has_weights[:,None], external_ifmap[:,None], to_dram[:,None],  # [20:23]
        rel_compute[:,None],                                            # [23]
    ], axis=1).astype(np.float32)

    return X24, has_weights, external_ifmap


def build_d_free_mask(D_raw):
    """
    [N_L, 3] bool — True where the slot is free to predict.
    A slot is free iff D_raw != -1. Value -1 means the SA never mutates this
    slot (ifmap from predecessor output, weight reused, or ofmap stays on-chip).
    Verified against src/schnode.cpp lines 70-72 and light_placement.cpp
    change_DRAM() which skips any slot where layer_DRAM == -1.
    """
    return (D_raw != -1).astype(bool)


# ── Normaliser ────────────────────────────────────────────────────────────────
class Normaliser:
    C_MAX = 4096; SPATIAL_MAX = 512; MAC_MAX = 5e10; BYTES_MAX = 1e9
    XHW_LOG_IDX = {2: 512, 3: 1024, 7: 64, 8: 128}
    XHW_LIN_MAX = {0: 8, 1: 4, 4: 1024, 5: 64, 6: 16}

    def __init__(self):
        self.mu_e = 0.0; self.sigma_e = 1.0
        self.mu_d = 0.0; self.sigma_d = 1.0

    def fit(self, energies, latencies):
        log_e = np.log1p(np.array(energies, dtype=np.float64))
        log_d = np.log1p(np.array(latencies, dtype=np.float64))
        self.mu_e = float(log_e.mean()); self.sigma_e = float(log_e.std()) or 1.0
        self.mu_d = float(log_d.mean()); self.sigma_d = float(log_d.std()) or 1.0

    def norm_X(self, X_raw):
        """X_raw: [N_L,24] per spec column layout. Returns normalised [N_L,24] in [0,1]."""
        X = X_raw.copy().astype(np.float32)
        for i, mx in [(7, self.C_MAX), (8, self.SPATIAL_MAX), (9, self.SPATIAL_MAX),
                      (10, self.C_MAX), (11, self.SPATIAL_MAX), (12, self.SPATIAL_MAX)]:
            X[:, i] = np.log1p(np.maximum(X[:, i], 0)) / np.log1p(mx)
        X[:, 13] = np.clip((X[:, 13] - 1) / 6, 0, 1)   # kR
        X[:, 14] = np.clip((X[:, 14] - 1) / 6, 0, 1)   # kS
        X[:, 15] = np.clip((X[:, 15] - 1) / 3, 0, 1)   # stride
        X[:, 16] = np.log1p(np.maximum(X[:, 16], 0)) / np.log1p(self.MAC_MAX)
        for i in [17, 18, 19]:
            X[:, i] = np.log1p(np.maximum(X[:, i], 0)) / np.log1p(self.BYTES_MAX)
        return np.clip(X, 0, 1)

    def norm_xhw(self, xhw):
        out = np.zeros(9, dtype=np.float32)
        for i, v in enumerate(xhw):
            if i in self.XHW_LOG_IDX:
                out[i] = math.log1p(v) / math.log1p(self.XHW_LOG_IDX[i])
            else:
                out[i] = v / self.XHW_LIN_MAX[i]
        return out

    @staticmethod
    def norm_T(T_raw, C_out, H_out, W_out, batch_size):
        T = T_raw.astype(np.float32)
        T[:, 0] = T[:, 0] / max(batch_size, 1)
        T[:, 1] = T[:, 1] / np.maximum(C_out, 1)
        T[:, 2] = T[:, 2] / np.maximum(H_out, 1)
        T[:, 3] = T[:, 3] / np.maximum(W_out, 1)
        return np.clip(T, 0, 1)

    @staticmethod
    def norm_P(P_raw, N_L, siz):
        P = P_raw.astype(np.float32)
        P[:, 0] = P[:, 0] / max(N_L - 1, 1)
        for i in range(len(P)):
            P[i, 1] = P_raw[i, 1] / max(int(siz[int(P_raw[i, 0])]) - 1, 1)
        return np.clip(P, 0, 1)

    def norm_labels(self, e, d):
        return ((math.log1p(e) - self.mu_e) / self.sigma_e,
                (math.log1p(d) - self.mu_d) / self.sigma_d)


# ── Streaming packed-array builder (memory-safe) ──────────────────────────────
def count_rows(csv_paths):
    total = 0
    for p in csv_paths:
        with open(p) as f:
            total += sum(1 for _ in f) - 1  # minus header
    return total


def build_packed_arrays_streaming(csv_paths, norm, out_dir,
                                   max_NL=MAX_NL, max_NC=MAX_NC, verbose=True):
    """
    Streams CSV rows directly into pre-allocated memory-mapped .npy files.
    Peak RAM stays ~constant (<1GB) regardless of dataset size.
    Returns the number of rows actually packed.
    """
    os.makedirs(out_dir, exist_ok=True)

    n_total = count_rows(csv_paths)
    if verbose:
        print(f"  counted {n_total:,} rows across {len(csv_paths)} files")

    specs = {
        "X":         ((n_total, max_NL, 24),      np.float16),
        "A":         ((n_total, max_NL, max_NL),  np.int8),
        "xhw":       ((n_total, 9),                np.float16),
        "T":         ((n_total, max_NL, 4),       np.float16),
        "core_frac": ((n_total, max_NL),          np.float16),  # cores_for_layer / NC
        "D_raw":     ((n_total, max_NL, 3),       np.int8),
        "P":         ((n_total, max_NC, 2),       np.float16),
        "layerno":   ((n_total, max_NC),          np.int8),
        "dfree":     ((n_total, max_NL, 3),       np.int8),
        "e_norm":    ((n_total,),                  np.float32),
        "d_norm":    ((n_total,),                  np.float32),
        "N_L":       ((n_total,),                  np.int8),
        "N_C":       ((n_total,),                  np.int8),
    }
    mm = {k: np.lib.format.open_memmap(os.path.join(out_dir, f"{k}.npy"),
                                       mode="w+", dtype=dt, shape=shp)
          for k, (shp, dt) in specs.items()}

    idx = 0
    skipped = 0
    skip_reasons = {}
    for path in csv_paths:
        t0 = time.time(); n_before = idx
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    xhw_raw = parse_xhw(row["x_hw"])

                    T_raw, D_raw, X_raw9, P_raw, A, N_L, N_C = parse_segment(
                        row, max_NL, max_NC)

                    X24, has_weights, external_ifmap = expand_X(X_raw9, A, N_L)
                    dfree = build_d_free_mask(D_raw)

                    C_out, H_out, W_out = X24[:,10], X24[:,11], X24[:,12]
                    batch_inf = max(int(T_raw[:,0].max()), 1)
                    siz = np.bincount(P_raw[:,0], minlength=N_L).astype(np.int32)

                    X_n = norm.norm_X(X24)
                    T_n = Normaliser.norm_T(T_raw, C_out, H_out, W_out, batch_inf)
                    P_n = Normaliser.norm_P(P_raw, N_L, siz)
                    e_n, d_n = norm.norm_labels(
                        float(row["energy_pJ"]), float(row["latency_cycles"]))

                    mm["X"][idx, :N_L]         = X_n
                    mm["A"][idx, :N_L, :N_L]   = A.astype(np.int8)
                    mm["T"][idx, :N_L]         = T_n
                    mm["core_frac"][idx, :N_L] = (siz / max(N_C, 1)).astype(np.float16)
                    mm["D_raw"][idx, :N_L]     = D_raw
                    mm["P"][idx, :N_C]         = P_n
                    mm["layerno"][idx, :N_C]   = P_raw[:,0]
                    mm["dfree"][idx, :N_L]     = dfree
                    mm["xhw"][idx]             = norm.norm_xhw(xhw_raw)
                    mm["e_norm"][idx]          = e_n
                    mm["d_norm"][idx]          = d_n
                    mm["N_L"][idx]             = N_L
                    mm["N_C"][idx]             = N_C
                    idx += 1
                except Exception as e:
                    skipped += 1
                    key = f"{type(e).__name__}: {e}"
                    skip_reasons[key] = skip_reasons.get(key, 0) + 1
                    continue
        if verbose:
            print(f"  {os.path.basename(path):<30} "
                  f"+{idx-n_before:>9,} rows  ({time.time()-t0:.1f}s)")

    if verbose:
        print(f"  skipped {skipped:,}, packed {idx:,}/{n_total:,}")
        if skip_reasons:
            print(f"  skip reasons:")
            for reason, count in sorted(skip_reasons.items(), key=lambda kv: -kv[1])[:10]:
                print(f"    {count:>9,}  {reason}")

    for arr in mm.values():
        arr.flush()
    del mm

    # Trim if any rows were skipped (processes one array at a time)
    if idx < n_total:
        if verbose:
            print(f"  trimming arrays from {n_total:,} -> {idx:,} rows...")
        for k in specs:
            full = np.load(os.path.join(out_dir, f"{k}.npy"), mmap_mode="r")
            trimmed = np.array(full[:idx])
            del full
            np.save(os.path.join(out_dir, f"{k}.npy"), trimmed)
            del trimmed

    return idx


def cache_size_gb(cache_dir):
    total = sum(os.path.getsize(os.path.join(cache_dir, f))
                for f in os.listdir(cache_dir) if f.endswith(".npy"))
    return total / 1e9


# ============================================================================
# Main
# ============================================================================
if __name__ == "__main__":

    # ── Step 1: collect ALL CSV paths into one pool ────────────────────────────
    # No file-level train/val/test split here. build_balanced_subset in
    # train_spm_v7.py samples from the single pool and creates balanced
    # train/val/test subsets with identical NL×NC distributions.
    # Splitting by file caused val/test to have completely different NL and NC
    # distributions from train (e.g. val was NC=64 only, test was NC=36 only).
    all_csvs = sorted(glob.glob("vae_segment_data/**/CONFIG_*.csv", recursive=True))
    if not all_csvs:
        raise FileNotFoundError("No CSV files found in vae_segment_data/.")
    print(f"Found {len(all_csvs)} CSV files — packing all into single pool")
    for p in all_csvs:
        print(f"  {p}")

    # ── Step 2: normaliser stats ────────────────────────────────────────────────
    norm_stats_path = os.path.join(CACHE_ROOT, "norm_stats.json")
    norm = Normaliser()
    if os.path.exists(norm_stats_path):
        with open(norm_stats_path) as f:
            stats = json.load(f)
        norm.mu_e, norm.sigma_e = stats["mu_e"], stats["sigma_e"]
        norm.mu_d, norm.sigma_d = stats["mu_d"], stats["sigma_d"]
        print(f"\nLoaded normaliser stats from {norm_stats_path}")
    else:
        print("\nFitting normaliser on all CSV files...")
        energies, latencies = [], []
        for path in all_csvs:
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        energies.append(float(row["energy_pJ"]))
                        latencies.append(float(row["latency_cycles"]))
                    except (ValueError, KeyError):
                        pass
        norm.fit(energies, latencies)
        os.makedirs(CACHE_ROOT, exist_ok=True)
        with open(norm_stats_path, "w") as f:
            json.dump({"mu_e": norm.mu_e, "sigma_e": norm.sigma_e,
                       "mu_d": norm.mu_d, "sigma_d": norm.sigma_d}, f, indent=2)
        print(f"Fitted on {len(energies):,} samples, saved -> {norm_stats_path}")

    print(f"  mu_e={norm.mu_e:.4f}  sigma_e={norm.sigma_e:.4f}  "
          f"mu_d={norm.mu_d:.4f}  sigma_d={norm.sigma_d:.4f}")

    # ── Step 3: build single packed-array cache from all files ──────────────────
    split_dir = os.path.join(CACHE_ROOT, "train")
    marker = os.path.join(split_dir, "N_L.npy")

    if os.path.exists(marker):
        print(f"\n[pool] cache already exists at {split_dir}/ — skipping")
    else:
        print(f"\n[pool] building cache from all {len(all_csvs)} files...")
        t0 = time.time()
        n_packed = build_packed_arrays_streaming(all_csvs, norm, split_dir, verbose=True)
        print(f"[pool] cache built in {time.time()-t0:.1f}s, "
              f"{n_packed:,} rows, {cache_size_gb(split_dir):.2f} GB -> {split_dir}/")

    print(f"\nDone. Single pool cache ready under {CACHE_ROOT}/train/")
    print(f"Use --cache-root {CACHE_ROOT} when running train_spm_v7.py")
    print(f"build_balanced_subset will sample 200k/25k/25k from this pool with")
    print(f"matched NL x NC distributions across train/val/test.")