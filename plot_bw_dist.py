import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

OUTDIR   = "./results_apg"
AW_L1    = 8.0    # L1 access width = vector_len bytes (MAC_DIM=1024: vecSize=8)
AW_L2    = 64.0   # L2 access width = vector_len * lane_len bytes (MAC_DIM=1024: 8*8=64)

N_LAYERS = {
    "llama2_7b":  32,
    "opt_6p7b":   32,
    "llama3_3b":  28,
    "llama3_8b":  32,
}
MODEL_DISPLAY = {
    "llama2_7b":  "Llama-2 7B",
    "opt_6p7b":   "OPT-6.7B",
    "llama3_3b":  "Llama-3.2 3B",
    "llama3_8b":  "Llama-3 8B",
}

COLOR_P90_L1  = "#5B9BD5"
COLOR_MAX_L1  = "#2E75B6"
COLOR_P90_L2  = "#ED7D31"
COLOR_MAX_L2  = "#C55A11"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif":  ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 13,
})

for model, model_name in MODEL_DISPLAY.items():
    bw_path = f"{OUTDIR}/{model}_bw_dist.csv"
    if not os.path.exists(bw_path):
        print(f"Skipping {model} — {bw_path} not found")
        continue

    df = pd.read_csv(bw_path)
    for c in ["al1_bw_GBs","wl1_bw_GBs","ol1_bw_GBs","ol2_bw_GBs","ul3_bw_GBs"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # L1 freq = (al1 + wl1 + ol1) / AW per tile
    df["l1_freq_GHz"] = (df["al1_bw_GBs"] + df["wl1_bw_GBs"] + df["ol1_bw_GBs"]) / AW_L1
    df["l2_freq_GHz"] = df["ul3_bw_GBs"] / AW_L2

    batch_sizes = sorted(df["batch"].astype(int).unique())
    ubuf_sizes  = sorted(df["ubuf_kb"].astype(int).unique())
    n_batch     = len(batch_sizes)

    xtick_labels = [f"{u}KB" for u in ubuf_sizes]

    x     = np.arange(len(ubuf_sizes))
    bw    = 0.18
    offsets = [-1.5*bw, -0.5*bw, 0.5*bw, 1.5*bw]

    fig, axes = plt.subplots(1, n_batch, figsize=(4.5*n_batch, 4.5), sharey=False)
    if n_batch == 1:
        axes = [axes]

    for col, bb in enumerate(batch_sizes):
        ax = axes[col]
        df_b = df[df["batch"].astype(int) == int(bb)]

        p90_l1, max_l1 = [], []
        p90_l2, max_l2 = [], []

        for u in ubuf_sizes:
            df_u = df_b[df_b["ubuf_kb"].astype(int) == int(u)].dropna(subset=["l1_freq_GHz","l2_freq_GHz"])
            if len(df_u) == 0:
                p90_l1.append(0); max_l1.append(0)
                p90_l2.append(0); max_l2.append(0)
            else:
                p90_l1.append(np.percentile(df_u["l1_freq_GHz"], 90))
                max_l1.append(np.max(df_u["l1_freq_GHz"]))
                p90_l2.append(np.percentile(df_u["l2_freq_GHz"], 90))
                max_l2.append(np.max(df_u["l2_freq_GHz"]))

        b0 = ax.bar(x + offsets[0], p90_l1, bw, color=COLOR_P90_L1,
                    edgecolor="black", linewidth=1.2, label="P90 L1")
        b1 = ax.bar(x + offsets[1], max_l1, bw, color=COLOR_MAX_L1,
                    edgecolor="black", linewidth=1.2, label="Max L1")
        b2 = ax.bar(x + offsets[2], p90_l2, bw, color=COLOR_P90_L2,
                    edgecolor="black", linewidth=1.2, label="P90 L2")
        b3 = ax.bar(x + offsets[3], max_l2, bw, color=COLOR_MAX_L2,
                    edgecolor="black", linewidth=1.2, label="Max L2")

        # Annotate P90 values on top
        for i, (v1, v2) in enumerate(zip(p90_l1, p90_l2)):
            ax.text(x[i]+offsets[0], v1+0.01, f"{v1:.2f}",
                    ha="center", va="bottom", fontsize=9, color=COLOR_P90_L1, fontweight="bold")
            ax.text(x[i]+offsets[2], v2+0.01, f"{v2:.2f}",
                    ha="center", va="bottom", fontsize=9, color=COLOR_P90_L2, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels, fontsize=11)
        ax.set_xlabel("Total L2 Cache (MB)", fontweight="bold", fontsize=12)
        ax.set_title(f"Batch = {bb}", fontsize=13, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)

        if col == 0:
            ax.set_ylabel("Access Frequency (GHz)", fontweight="bold", fontsize=12)

    # Shared legend
    handles = [b0, b1, b2, b3]
    labels  = ["P90 L1", "Max L1", "P90 L2 (UL3)", "Max L2 (UL3)"]
    fig.legend(handles, labels,
               loc="lower center", ncol=4, fontsize=12,
               frameon=True, edgecolor="black", fancybox=False,
               bbox_to_anchor=(0.5, -0.06))

    fig.suptitle(f"{model_name} — Access Frequency Distribution",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()

    out = f"{OUTDIR}/{model}_freq_dist.pdf"
    plt.savefig(out, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")