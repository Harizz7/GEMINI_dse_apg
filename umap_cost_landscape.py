#!/usr/bin/env python3
"""
umap_cost_landscape.py

UMAP of the SPM cost landscape at network level.
Each data point = one complete SPM configuration across all segments.
Feature vector = [placement_0, partition_0, layer_DRAM_0, placement_1, ...]
                  encoded as flat integer vectors, concatenated across all segments.
Color = min-max normalised cost (E, D, or EDP).

ML_DATA format (after C++ fix):
  ML_DATA,<seg_id>,<is_valid>,<energy_pJ>,<time_ns>,[placements],[partitions],[layer_DRAM]

Placements : 0->layerno:partno;1->layerno:partno;...  (one per core, always N_CORES entries)
Partitions : layerno->c:b:h:w;...                     (one per layer in segment)
layer_DRAM : layerno->ifmap:weight:ofmap;...           (one per layer in segment)
"""

import os
import re
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import umap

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

# ── Hardware config ────────────────────────────────────────────────────────────
TECH    = "12"
MM      = 0
NN      = 2        # ResNet-50
XX = YY = 6
SS      = XX // 2
BB      = 32
XCUT = YCUT = XX // 2
PKG     = "SI"
IO_TYPE = "UCIe"
BW_NOP  = 100
DDR     = "GDDR6X"
BW_D    = 72
BW_NOC  = 68
MAC_DIM = 1024
UL3_KB  = 64
N_CORES = XX * YY  # 36

BINARY  = "./build/stschedule"
OUT_DIR = "plots/umap_landscape"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Leakage ───────────────────────────────────────────────────────────────────
P_DYN_MAC_MW = 0.018 * (3.67 / 1.27) / 2.28 * 0.5
SRAM_LEAK_TABLE = {
    42: 11.96, 128: 35.9183673, 256: 69.2117551,
    512: 131.835755, 1024: 263.640816, 2048: 527.346939, 4096: 1054.69388,
}

def _interp_sram_leak(ul3_kb):
    if ul3_kb in SRAM_LEAK_TABLE:
        return SRAM_LEAK_TABLE[ul3_kb]
    keys = sorted(SRAM_LEAK_TABLE)
    for lo, hi in zip(keys, keys[1:]):
        if lo < ul3_kb < hi:
            t = (ul3_kb - lo) / (hi - lo)
            return SRAM_LEAK_TABLE[lo] + t * (SRAM_LEAK_TABLE[hi] - SRAM_LEAK_TABLE[lo])
    raise ValueError(f"ul3_kb={ul3_kb} outside range")

def leakage_pj(delay_ns):
    s = delay_ns
    return (
        P_DYN_MAC_MW * MAC_DIM * N_CORES * s
        + (SRAM_LEAK_TABLE[42]       / 2.28) * N_CORES * s
        + (_interp_sram_leak(UL3_KB) / 2.28) * N_CORES * s
        + (1500.0                    / 2.28) * s
    )

# ── Dataset config ─────────────────────────────────────────────────────────────
N_DATASET_RUNS = 200
RR_DATASET     = 50
N_SAMPLES      = 10_000
MAX_WORKERS    = 72

# ── ML_DATA parsing ───────────────────────────────────────────────────────────
def _parse_placements(s):
    # "0->layerno:partno;1->layerno:partno;..."
    # returns flat list: [layerno_0, partno_0, layerno_1, partno_1, ...]  (2*N_CORES ints)
    out = []
    if not s:
        return None
    for token in s.split(";"):
        _, rhs = token.split("->")
        layerno, partno = rhs.split(":")
        out.extend([int(layerno), int(partno)])
    if len(out) != 2 * N_CORES:
        return None
    return out

def _parse_partitions(s):
    # "layerno->c:b:h:w;..."
    # returns dict: {layerno: [c, b, h, w]}
    out = {}
    if not s:
        return out
    for token in s.split(";"):
        lhs, rhs = token.split("->")
        vals = list(map(int, rhs.split(":")))
        out[int(lhs)] = vals   # [c, b, h, w]
    return out

def _parse_layer_dram(s):
    # "layerno->ifmap:weight:ofmap;..."
    # returns dict: {layerno: [ifmap, weight, ofmap]}
    out = {}
    if not s:
        return out
    for token in s.split(";"):
        lhs, rhs = token.split("->")
        vals = list(map(int, rhs.split(":")))
        out[int(lhs)] = vals
    return out

def _make_stdin(rr, ff):
    return (f"{TECH} {MM} {NN} {XX} {YY} {SS} {BB} {rr} {ff} "
            f"{XCUT} {YCUT} {PKG} {IO_TYPE} {BW_NOP} {DDR} {BW_D} {BW_NOC} "
            f"{MAC_DIM} {UL3_KB} 0")

def _run_once(_):
    result = subprocess.run(
        [BINARY], input=_make_stdin(RR_DATASET, 1),
        capture_output=True, text=True,
    )
    rows = defaultdict(list)
    for line in result.stdout.splitlines():
        if not line.startswith("ML_DATA"):
            continue
        parts = line.split(",", 7)
        if len(parts) < 8:
            continue
        seg_id   = int(parts[1])
        is_valid = int(parts[2])
        if is_valid != 1:
            continue
        energy = float(parts[3])
        delay  = float(parts[4])
        pl_str = parts[5].strip("[]")
        pa_str = parts[6].strip("[]")
        dr_str = parts[7].strip("[]\n")

        pl = _parse_placements(pl_str)
        pa = _parse_partitions(pa_str)
        dr = _parse_layer_dram(dr_str)
        if pl is None:
            continue
        rows[seg_id].append((energy, delay, pl, pa, dr))
    return dict(rows)


# ── Build dataset ─────────────────────────────────────────────────────────────
def build_dataset():
    print(f"Generating dataset: {N_DATASET_RUNS} runs × {RR_DATASET} mutations …")

    seg_data = defaultdict(list)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for rows in ex.map(_run_once, range(N_DATASET_RUNS)):
            for sid, entries in rows.items():
                seg_data[sid].extend(entries)

    seg_ids = sorted(seg_data)
    S = len(seg_ids)

    # Layer order per segment — DP is deterministic, same across all runs
    seg_layer_order = {}
    for sid in seg_ids:
        _, _, _, pa, _ = seg_data[sid][0]
        seg_layer_order[sid] = sorted(pa.keys())
        print(f"  Seg {sid}: {len(seg_data[sid]):,} samples, layers={seg_layer_order[sid]}")

    # Cost arrays
    seg_arrs_cost = [
        np.array([(e, d) for e, d, _, _, _ in seg_data[sid]], dtype=np.float64)
        for sid in seg_ids
    ]
    counts = [len(a) for a in seg_arrs_cost]

    possible = int(np.prod(counts, dtype=np.float64))
    n_take   = min(N_SAMPLES, possible)
    print(f"  Possible combos: {possible:,}  →  sampling {n_take:,}")

    rng = np.random.default_rng(42)
    idx = np.stack([rng.integers(0, c, n_take) for c in counts], axis=1)
    N = len(idx)

    # ── Build SPM feature matrix ───────────────────────────────────────────────
    # Per segment: placement (2*N_CORES) + partition (N_layers*4) + layer_DRAM (N_layers*3)
    feat_parts = []
    for k, sid in enumerate(seg_ids):
        layers = seg_layer_order[sid]
        NL     = len(layers)
        dim_k  = 2 * N_CORES + NL * 4 + NL * 3
        arr_k  = np.zeros((len(seg_data[sid]), dim_k), dtype=np.float32)
        for i, (e, d, pl, pa, dr) in enumerate(seg_data[sid]):
            vec = list(pl)
            for lay in layers:
                vec.extend(pa.get(lay, [0, 0, 0, 0]))
            for lay in layers:
                vec.extend(dr.get(lay, [0, 0, 0]))
            arr_k[i] = vec
        feat_parts.append(arr_k)

    feat_segs = [feat_parts[k][idx[:, k]] for k in range(S)]
    X = np.hstack(feat_segs)
    print(f"  SPM feature matrix: {X.shape}  (N × total_dim)")

    total_e = sum(seg_arrs_cost[k][idx[:, k], 0] for k in range(S))
    total_d = sum(seg_arrs_cost[k][idx[:, k], 1] for k in range(S))

    return X, total_e, total_d


# ── UMAP + plot ───────────────────────────────────────────────────────────────
UMAP_N_NEIGHBORS  = 15
UMAP_MIN_DIST     = 0.1
UMAP_N_COMPONENTS = 2
# UMAP on 1M points is heavy; subsample for embedding, then color all points
UMAP_SUBSAMPLE    = N_SAMPLES   # fit and transform on all points

N_GRID = 60   # bins per UMAP axis for surface

N_GRID = 60   # bins per UMAP axis for surface

COST_LABELS = {
    "E":   "Normalised Energy",
    "D":   "Normalised Delay",
    "EDP": "Normalised EDP",
}

def plot_umap(u1, u2, z_norm, cost_name):
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure(figsize=(6, 4))
    ax  = fig.add_subplot(111, projection="3d")

    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("white")
    ax.yaxis.pane.set_edgecolor("white")
    ax.zaxis.pane.set_edgecolor("white")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    surf = ax.plot_trisurf(
        u1, u2, z_norm,
        cmap="turbo",
        vmin=0.0, vmax=1.0,
        antialiased=True,
    )

    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, pad=0.12)
    # cbar.set_label(COST_LABELS[cost_name], fontweight="bold")
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

    ax.set_xlabel("UMAP-1", fontweight="bold", labelpad=4)
    ax.set_ylabel("UMAP-2", fontweight="bold", labelpad=4)
    ax.set_zlabel(COST_LABELS[cost_name], fontweight="bold", labelpad=4)
    ax.set_zlim(0.0, 1.0)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, f"umap_landscape_{cost_name}.pdf")
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


def main():
    X, total_e, total_d = build_dataset()
    edp = total_e * total_d
    N   = len(total_e)

    print(f"\nFitting UMAP on all {N:,} points (n_neighbors={UMAP_N_NEIGHBORS}) …")
    reducer = umap.UMAP(
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        n_components=UMAP_N_COMPONENTS,
        metric="euclidean",
        random_state=42,
    )
    coords = reducer.fit_transform(X)
    u1, u2 = coords[:, 0], coords[:, 1]

    metrics = {"E": total_e, "D": total_d, "EDP": edp}

    for key, vals in metrics.items():
        lo, hi = vals.min(), vals.max()
        z_norm = (vals - lo) / (hi - lo)
        print(f"\nPlotting {key} …")
        plot_umap(u1, u2, z_norm, key)

    print("\nDone.")


if __name__ == "__main__":
    main()
