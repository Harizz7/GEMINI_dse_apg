import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

FREQ_GHZ          = 1.0
OUTDIR            = "./results_apg_decode"
THRESH1_US        = 20.0
THRESH2_US        = 200.0
BATCH_SIZES       = [16, 32, 64, 128]          # ← all batches become subplots
L1_L2_PER_CORE_KB = 8 + 4 + 2 + 28
L1_MEMS = {"AL1", "WL1", "OL1", "OL2"}
L2_MEMS = {"UL3"}
UBUF_SIZES = [128, 256, 512, 1024, 2048, 4096]
MODELS = {
    "llama2_7b":  "Llama-2 7B",
    "opt_6p7b":   "OPT-6.7B",
    "llama3_3b":  "Llama-3.2 3B",
    "llama3_8b":  "Llama-3 8B",
}
plt.rcParams.update({
    "font.family": "serif",
    "font.serif":  ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 13,
})
COLOR_20  = "#5B9BD5"
COLOR_200 = "#ED7D31"

total_cache_mb = [(u + 0) * 36 / 1024 for u in UBUF_SIZES]
xtick_labels   = [f"{v:.0f}" for v in total_cache_mb]

def load_lifetime(path):
    df = pd.read_csv(path)
    valid_mem = {"AL1", "WL1", "OL1", "OL2", "UL3"}
    df = df[df["memory"].isin(valid_mem)].copy()
    df["lifetime_us"] = pd.to_numeric(df["lifetime_cycles"], errors="coerce") / FREQ_GHZ / 1000.0
    df["num_tiles"]   = pd.to_numeric(df["num_tiles"], errors="coerce").fillna(0)
    return df

def pct_within(df, thresh_us):
    total = df["num_tiles"].sum()
    if total == 0:
        return 0.0
    return df[df["lifetime_us"] <= thresh_us]["num_tiles"].sum() / total * 100.0

def collect(lifetime_dir, batch):
    f1_20, f1_200, f2_20, f2_200 = [], [], [], []
    for ubuf in UBUF_SIZES:
        path = f"{lifetime_dir}/lifetime_b{batch}_ul3{ubuf}.csv"
        if not os.path.exists(path):
            f1_20.append(0); f1_200.append(0)
            f2_20.append(0); f2_200.append(0)
            continue
        df    = load_lifetime(path)
        df_l1 = df[df["memory"].isin(L1_MEMS)]
        df_l2 = df[df["memory"].isin(L2_MEMS)]
        f1_20.append(pct_within(df_l1, THRESH1_US))
        f1_200.append(pct_within(df_l1, THRESH2_US))
        f2_20.append(pct_within(df_l2, THRESH1_US))
        f2_200.append(pct_within(df_l2, THRESH2_US))
    return f1_20, f1_200, f2_20, f2_200

for model, model_name in MODELS.items():
    lifetime_dir = f"{OUTDIR}/{model}_lifetimes"
    if not os.path.isdir(lifetime_dir):
        print(f"Skipping {model} — {lifetime_dir} not found")
        continue

    n_batch = len(BATCH_SIZES)
    fig, axes = plt.subplots(1, n_batch, figsize=(3*n_batch, 3.5), sharey=True)
    if n_batch == 1:
        axes = [axes]

    x       = np.arange(len(UBUF_SIZES))
    bw      = 0.18
    offsets = [-1.5*bw, -0.5*bw, 0.5*bw, 1.5*bw]
    handles = None

    for col, batch in enumerate(BATCH_SIZES):
        ax = axes[col]
        f1_20, f1_200, f2_20, f2_200 = collect(lifetime_dir, batch)

        b0 = ax.bar(x+offsets[0], f1_20,  bw, color=COLOR_20,  edgecolor="black",
                    linewidth=1.2, label=f"L1, ≤{THRESH1_US:.0f}µs", hatch="")
        b1 = ax.bar(x+offsets[1], f1_200, bw, color=COLOR_200, edgecolor="black",
                    linewidth=1.2, label=f"L1, ≤{THRESH2_US:.0f}µs", hatch="")
        b2 = ax.bar(x+offsets[2], f2_20,  bw, color=COLOR_20,  edgecolor="black",
                    linewidth=1.2, label=f"L2, ≤{THRESH1_US:.0f}µs", hatch="///")
        b3 = ax.bar(x+offsets[3], f2_200, bw, color=COLOR_200, edgecolor="black",
                    linewidth=1.2, label=f"L2, ≤{THRESH2_US:.0f}µs", hatch="///")

        if handles is None:
            handles = [b0, b1, b2, b3]
            labels  = [b0.get_label(), b1.get_label(), b2.get_label(), b3.get_label()]

        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels, fontsize=13)
        ax.set_xlabel("L2 Cache Size (MB)", fontweight="bold", fontsize=13)
        ax.set_title(f"Batch = {batch}", fontsize=14, fontweight="bold")
        ax.set_ylim(0, 115)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        if col == 0:
            ax.set_ylabel("% Tiles", fontweight="bold", fontsize=13)

    fig.suptitle(f"{model_name}", fontsize=15, fontweight="bold", y=1.00, color="magenta")
    fig.legend(handles, labels,
               loc="lower center", ncol=4, fontsize=12,
               frameon=True, edgecolor="black", fancybox=False,
               bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    out = f"{OUTDIR}/{model}_lifetime_dist.pdf"
    plt.savefig(out, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")