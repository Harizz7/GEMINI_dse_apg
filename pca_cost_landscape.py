#!/usr/bin/env python3
"""
pca_cost_landscape.py

PCA of the SPM cost landscape for a fixed hardware config + fixed DP segmentation.
Feature vector per combination: [e_0, d_0, e_1, d_1, ..., e_{S-1}, d_{S-1}]
Outputs one 3D surface PDF per cost metric (E, D, EDP):
  - X axis : PC1
  - Y axis : PC2
  - Z axis : min-max normalised cost (0–1), also used as heatmap colour
"""

import os
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401 (registers projection)
from scipy.stats import binned_statistic_2d
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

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

BINARY  = "./build/stschedule"
OUT_DIR = "plots/pca_landscape"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Leakage model ──────────────────────────────────────────────────────────────
NUM_CORES    = XX * YY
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
    raise ValueError(f"ul3_kb={ul3_kb} outside leakage table range")

def leakage_pj(delay_ns):
    s = delay_ns
    return (
        P_DYN_MAC_MW * MAC_DIM * NUM_CORES * s
        + (SRAM_LEAK_TABLE[42]       / 2.28) * NUM_CORES * s
        + (_interp_sram_leak(UL3_KB) / 2.28) * NUM_CORES * s
        + (1500.0                    / 2.28) * s
    )

# ── Dataset config ─────────────────────────────────────────────────────────────
N_DATASET_RUNS = 200
RR_DATASET     = 50
N_SAMPLES      = 1_000_000
MAX_WORKERS    = 72
N_GRID         = 100    # bins per PC axis for surface

# ── Dataset generation ─────────────────────────────────────────────────────────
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
        parts = line.split(",", 6)
        if len(parts) < 5 or int(parts[2]) != 1:
            continue
        rows[int(parts[1])].append((float(parts[3]), float(parts[4])))
    return rows

def build_dataset():
    print(f"Generating dataset: {N_DATASET_RUNS} runs × {RR_DATASET} mutations …")
    seg_data = defaultdict(list)
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        for rows in ex.map(_run_once, range(N_DATASET_RUNS)):
            for sid, pairs in rows.items():
                seg_data[sid].extend(pairs)

    seg_ids  = sorted(seg_data)
    seg_arrs = [np.array(seg_data[sid]) for sid in seg_ids]
    S = len(seg_ids)
    print(f"  Segments: {S}")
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

    # Feature matrix X: (N, 2S)  — [e_0, d_0, e_1, d_1, ..., e_{S-1}, d_{S-1}]
    X = np.hstack([
        np.stack([seg_arrs[k][idx[:, k], 0],
                  seg_arrs[k][idx[:, k], 1]], axis=1)
        for k in range(S)
    ])

    # Total cost (with leakage)
    total_e = sum(seg_arrs[k][idx[:, k], 0] for k in range(S))
    total_d = sum(seg_arrs[k][idx[:, k], 1] for k in range(S))
    total_e = total_e + leakage_pj(total_d)

    print(f"  Feature matrix shape: {X.shape}  (N × 2S)")
    return X, total_e, total_d


# ── Plotting ───────────────────────────────────────────────────────────────────
def plot_surface(pc1, pc2, z_norm, cost_name, title):
    # Bin scattered (pc1, pc2, z) onto a regular grid, take mean z per bin
    stat, x_edges, y_edges, _ = binned_statistic_2d(
        pc1, pc2, z_norm,
        statistic="mean",
        bins=N_GRID,
    )

    xc = 0.5 * (x_edges[:-1] + x_edges[1:])
    yc = 0.5 * (y_edges[:-1] + y_edges[1:])
    Xg, Yg = np.meshgrid(xc, yc, indexing="ij")  # (N_GRID, N_GRID)

    fig = plt.figure(figsize=(6, 5))
    ax  = fig.add_subplot(111, projection="3d")

    surf = ax.plot_surface(
        Xg, Yg, stat,
        cmap="plasma",
        vmin=0.0, vmax=1.0,
        linewidth=0,
        antialiased=True,
        rcount=N_GRID,
        ccount=N_GRID,
    )

    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, pad=0.12)
    cbar.set_label("Normalised cost", fontweight="bold")
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

    ax.set_xlabel("PC1", fontweight="bold", labelpad=8)
    ax.set_ylabel("PC2", fontweight="bold", labelpad=8)
    ax.set_zlabel("Norm. cost", fontweight="bold", labelpad=8)
    ax.set_zlim(0.0, 1.0)
    ax.set_title(title, fontweight="bold", pad=14)

    plt.tight_layout()
    out = os.path.join(OUT_DIR, f"pca_landscape_{cost_name}.pdf")
    plt.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out}")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    X, total_e, total_d = build_dataset()
    edp = total_e * total_d

    # PCA fitted once; same projection used for all three cost plots
    print("\nFitting PCA …")
    scaler = StandardScaler()
    X_std  = scaler.fit_transform(X)
    pca    = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_std)
    pc1, pc2 = coords[:, 0], coords[:, 1]
    print(f"  Explained variance: PC1={pca.explained_variance_ratio_[0]:.3f}  "
          f"PC2={pca.explained_variance_ratio_[1]:.3f}")

    metrics = {
        "E":   (total_e, "ResNet-50  —  Energy cost landscape"),
        "D":   (total_d, "ResNet-50  —  Delay cost landscape"),
        "EDP": (edp,     "ResNet-50  —  EDP cost landscape"),
    }

    for key, (vals, title) in metrics.items():
        lo, hi = vals.min(), vals.max()
        z_norm = (vals - lo) / (hi - lo)
        print(f"\nPlotting {key} …")
        plot_surface(pc1, pc2, z_norm, key, title)

    print("\nDone.")


if __name__ == "__main__":
    main()
