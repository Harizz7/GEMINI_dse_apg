import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import glob
import os
import sys

# ── Config ────────────────────────────────────────────────────────────────────
FREQ_GHZ    = 1.0          # 1 GHz -> 1 cycle = 1 ns = 0.001 us
OUTDIR      = "./results_apg"
THRESH1_US  = 20.0         # first vertical dashed line
THRESH2_US  = 200.0        # second vertical dashed line
N_BINS      = 80

BATCH_SIZES = [16, 32, 64]

# Ordered rows per subplot (7 operand-memory pairs)
ROWS = [
    ("ifmap",  "AL1",  "ifmap – L1"),
    ("weight", "WL1",  "filter – L1"),
    ("psum",   "OL1",  "psum – L1"),
    ("ofmap",  "OL2",  "ofmap – L1"),
    ("ifmap",  "UL3",  "ifmap – L2"),
    ("weight", "UL3",  "filter – L2"),
    ("ofmap",  "UL3",  "ofmap – L2"),
]

MODELS = {
    "llama2_7b":  "Llama-2 7B",
    "opt_6p7b":   "OPT-6.7B",
    "llama3_3b":  "Llama-3.2 3B",
    "llama3_8b":  "Llama-3 8B",
}

plt.rcParams.update({
    "font.family":  "serif",
    "font.serif":   ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11,
})

def cycles_to_us(c):
    return c / FREQ_GHZ / 1000.0

def weighted_percentile(vals, weights, p):
    idx  = np.argsort(vals)
    vals = vals[idx]; weights = weights[idx]
    cumw = np.cumsum(weights)
    return float(vals[cumw >= cumw[-1] * p / 100.0][0])

def pct_within(vals, weights, threshold_us):
    """Fraction of tiles with lifetime <= threshold_us."""
    mask = vals <= threshold_us
    return 100.0 * weights[mask].sum() / weights.sum() if weights.sum() > 0 else 0.0

# ── One figure per model ──────────────────────────────────────────────────────
for model, model_name in MODELS.items():
    lifetime_dir = f"{OUTDIR}/{model}_lifetimes"
    if not os.path.isdir(lifetime_dir):
        print(f"Skipping {model} — directory not found: {lifetime_dir}")
        continue

    n_rows    = len(ROWS)
    n_cols    = len(BATCH_SIZES)
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(4.5 * n_cols, 2.2 * n_rows),
                             constrained_layout=True)

    fig.suptitle(model_name, fontsize=14, fontweight="bold")

    # Collect all lifetime values across ubuf sizes to get global x range per row
    # (we merge across ubuf sizes for the same batch and row)
    for col, bb in enumerate(BATCH_SIZES):
        # Load and concatenate all ubuf CSVs for this batch
        ubuf_files = sorted(glob.glob(f"{lifetime_dir}/lifetime_b{bb}_ul3*.csv"))
        if not ubuf_files:
            for row in range(n_rows):
                axes[row][col].text(0.5, 0.5, "No data",
                                    ha="center", va="center",
                                    transform=axes[row][col].transAxes)
            continue

        dfs = []
        for f in ubuf_files:
            try:
                dfs.append(pd.read_csv(f))
            except Exception:
                pass
        if not dfs:
            continue
        df = pd.concat(dfs, ignore_index=True)
        df["lifetime_us"] = cycles_to_us(df["lifetime_cycles"])

        axes[0][col].set_title(f"Batch = {bb}", fontsize=12, fontweight="bold")

        for row, (operand, memory, row_label) in enumerate(ROWS):
            ax = axes[row][col]

            grp = df[(df["operand"] == operand) & (df["memory"] == memory)]
            if grp.empty:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                        transform=ax.transAxes, color="gray")
                ax.set_yticks([])
                if col == 0:
                    ax.set_ylabel(row_label, fontsize=10, fontweight="bold")
                continue

            vals    = grp["lifetime_us"].values
            weights = grp["num_tiles"].values.astype(np.float64)

            # Build histogram (weighted)
            lt_min, lt_max = vals.min(), vals.max()
            if lt_max == lt_min:
                lt_max = lt_min + 1e-6
            bins = np.linspace(lt_min, lt_max, N_BINS + 1)
            counts, edges = np.histogram(vals, bins=bins, weights=weights)

            ax.bar(edges[:-1], counts, width=np.diff(edges),
                   align="edge", color="#5B8DB8", edgecolor="none", alpha=0.85)

            # Vertical threshold lines
            ymax = counts.max() * 1.35 if counts.max() > 0 else 1
            ax.set_ylim(0, ymax)

            for thresh, color, label in [
                (THRESH1_US,  "#E15759", f"{THRESH1_US:.0f} µs"),
                (THRESH2_US,  "#F28E2B", f"{THRESH2_US:.0f} µs"),
            ]:
                if lt_min <= thresh <= lt_max * 1.1:
                    ax.axvline(thresh, color=color, linestyle="--", linewidth=1.5)
                    pct = pct_within(vals, weights, thresh)
                    ax.text(thresh, ymax * 0.92,
                            f"{pct:.1f}%",
                            color=color, fontsize=9, fontweight="bold",
                            ha="left" if thresh < (lt_min + lt_max) / 2 else "right",
                            va="top")

            # Axis labels
            ax.set_xlabel("Lifetime (µs)", fontsize=9)
            ax.yaxis.set_major_formatter(
                ticker.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6
                                     else (f"{x/1e3:.1f}K" if x >= 1e3 else f"{x:.0f}"))
            )
            if col == 0:
                ax.set_ylabel(row_label + "\n# tiles", fontsize=10, fontweight="bold")
            else:
                ax.set_ylabel("")

    out_pdf = f"{OUTDIR}/{model}_lifetime_hist.pdf"
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_pdf}")