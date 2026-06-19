import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

FREQ_HZ  = 1e9
OUTDIR   = "./results_apg_cnn"
BINARY   = "./build/stschedule"

# ── System config (match sweep script) ───────────────────────────────────────
SYSTEM_TOPS = 32
DRAM_BW     = 32
NOP_BW      = 100
NOC_BW      = 68
TOTAL_CORES = 16
L1_PER_CORE_KB = 8 + 4 + 2 + 28

COMPONENTS  = ["mac_pJ","buf_pJ","ubuf_pJ","noc_pJ","nop_pJ","dram_pJ"]
COMP_LABELS = ["MAC","L1 cache","L2 cache","NoC","NoP","DRAM"]
COMP_COLORS = ["#7FA6D6","#8BC79A","#F2A7B8","#A79BCF","#D8C58A","#8CC7D9"]
LINE_COLOR  = "#D62728"
OOM_COLOR   = "#1F77B4"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif":  ["STIXGeneral","DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 14,
})

def make_formatter():
    f = ScalarFormatter(useMathText=True)
    f.set_scientific(True)
    f.set_powerlimits((0,0))
    return f

# ── Load CSV ──────────────────────────────────────────────────────────────────
csv_path = f"{OUTDIR}/vgg_sweep.csv"
df = pd.read_csv(csv_path)
for c in ["total_energy_pJ","total_latency_cycles"] + COMPONENTS:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["images_per_s"] = df["batch"] / (df["total_latency_cycles"] / FREQ_HZ)
df["mJ_per_image"] = df["total_energy_pJ"] * 1e-9 / df["batch"]
for c in COMPONENTS:
    df[c+"_frac"] = df[c] / df["total_energy_pJ"]

batch_sizes = sorted(df["batch"].unique())
ubuf_sizes  = sorted(df["ubuf_kb"].unique())
n_ubuf      = len(ubuf_sizes)

total_cache_mb = [(u + L1_PER_CORE_KB) * TOTAL_CORES / 1024 for u in ubuf_sizes]

x     = np.arange(len(batch_sizes))
width = 0.45

# ── Figure 1: mJ/image + images/s, subplots per ubuf ─────────────────────────
fig1, axes1 = plt.subplots(1, n_ubuf, figsize=(5*n_ubuf, 4.5), sharey=False)
if n_ubuf == 1:
    axes1 = [axes1]

bar_handles = None

for col, u in enumerate(ubuf_sizes):
    ax_e = axes1[col]
    ax_t = ax_e.twinx()

    df_u = df[df["ubuf_kb"] == u].copy().sort_values("batch")

    valid_mask = [not row["total_energy_pJ"] != row["total_energy_pJ"]
                  for _, row in df_u.iterrows()]

    ips_vals = []
    mji_vals = []
    bottoms  = np.zeros(len(batch_sizes))
    bars     = []

    for i, bb in enumerate(batch_sizes):
        row = df_u[df_u["batch"] == bb]
        if len(row) == 0 or row["total_energy_pJ"].isna().all():
            ips_vals.append(None)
            mji_vals.append(None)
        else:
            ips_vals.append(float(row["images_per_s"].values[0]))
            mji_vals.append(float(row["mJ_per_image"].values[0]))

    for ci, (c, label, color) in enumerate(zip(COMPONENTS, COMP_LABELS, COMP_COLORS)):
        heights = []
        for i, bb in enumerate(batch_sizes):
            row = df_u[df_u["batch"] == bb]
            if len(row) == 0 or row["total_energy_pJ"].isna().all():
                heights.append(0)
            else:
                heights.append(float(row[c+"_frac"].values[0]) * float(row["mJ_per_image"].values[0]))
        b = ax_e.bar(x, heights, width, bottom=bottoms,
                     label=label, color=color,
                     edgecolor="black", linewidth=1.5)
        bars.append(b)
        bottoms += np.array(heights)

    if bar_handles is None:
        bar_handles = bars

    # OOM
    e_ymax = max([v for v in mji_vals if v is not None], default=1.0)
    for i, bb in enumerate(batch_sizes):
        if mji_vals[i] is None:
            ax_e.text(x[i], e_ymax * 0.05, "OOM",
                      ha="center", va="bottom",
                      fontsize=12, color=OOM_COLOR, fontweight="bold")

    # images/s line
    x_valid = [x[i] for i, v in enumerate(ips_vals) if v is not None]
    y_valid = [v for v in ips_vals if v is not None]
    if x_valid:
        ax_t.plot(x_valid, y_valid, marker="o", linewidth=2,
                  color=LINE_COLOR, zorder=5)

    # ratio annotations
    ips_base = next((v for v in ips_vals if v is not None), None)
    for i, tv in enumerate(ips_vals):
        if tv is not None and ips_base is not None:
            ax_t.text(x[i], tv * 1.02, f"{tv/ips_base:.2f}x",
                      ha="center", va="bottom",
                      fontsize=11, color=LINE_COLOR, fontweight="bold")

    ax_e.set_xticks(x)
    ax_e.set_xticklabels([str(b) for b in batch_sizes], fontsize=12)
    ax_e.set_xlabel("Batch Size", fontweight="bold", fontsize=13)
    total_cache = (u + L1_PER_CORE_KB) * TOTAL_CORES / 1024
    ax_e.set_title(f"L2={u} KB/core\n(Total cache={total_cache:.0f} MB)",
                   fontsize=13, fontweight="bold")
    ax_e.grid(axis="y", linestyle="--", alpha=0.3)
    ax_e.yaxis.set_major_formatter(make_formatter())

    if col == 0:
        ax_e.set_ylabel("mJ / image", fontsize=14, fontweight="bold")
    if col == n_ubuf - 1:
        ax_t.set_ylabel("Images / s", fontsize=14, fontweight="bold", color=LINE_COLOR)
    else:
        ax_t.set_ylabel("")

    ax_t.tick_params(axis="y", colors=LINE_COLOR)
    ax_t.spines["right"].set_color(LINE_COLOR)
    ax_t.yaxis.set_major_formatter(make_formatter())

    e_ymin, e_ymax = ax_e.get_ylim()
    ax_e.set_ylim(e_ymin, e_ymax * 1.12)
    t_ymin, t_ymax = ax_t.get_ylim()
    ax_t.set_ylim(t_ymin, t_ymax * 1.12)

title_str = (f"VGGNet — {SYSTEM_TOPS} TOPS  |  "
             f"BW_D={DRAM_BW} GB/s  |  "
             f"BW_NoP={NOP_BW} GB/s  |  "
             f"BW_NoC={NOC_BW} GB/s")

fig1.suptitle(title_str, fontsize=14, fontweight="bold", y=1.01)

if bar_handles:
    handles = [b.patches[0] for b in bar_handles]
    fig1.legend(handles, COMP_LABELS,
                loc="lower center", ncol=len(COMP_LABELS),
                fontsize=12, frameon=True, edgecolor="black",
                fancybox=False, bbox_to_anchor=(0.5, -0.08))

fig1.tight_layout(rect=[0, 0.05, 1, 1])
out1 = f"{OUTDIR}/vgg_energy_sweep.pdf"
fig1.savefig(out1, format="pdf", bbox_inches="tight")
plt.close()
print(f"Saved: {out1}")

# ── Figure 2: Utilization — subplots per ubuf ─────────────────────────────────
fig2, axes2 = plt.subplots(1, n_ubuf, figsize=(5*n_ubuf, 4.0), sharey=True)
if n_ubuf == 1:
    axes2 = [axes2]

for col, u in enumerate(ubuf_sizes):
    ax = axes2[col]
    df_u = df[df["ubuf_kb"] == u].copy().sort_values("batch")

    comp_vals, dram_vals = [], []
    for bb in batch_sizes:
        row = df_u[df_u["batch"] == bb]
        comp_vals.append(float(row["compute_util"].values[0])
                         if len(row) > 0 and not row["compute_util"].isna().all() else 0.0)
        dram_vals.append(float(row["dram_bw_util"].values[0])
                         if len(row) > 0 and not row["dram_bw_util"].isna().all() else 0.0)

    bar_w = 0.35
    ax.bar(x - bar_w/2, comp_vals, bar_w, label="Compute",
           color="#5B9BD5", edgecolor="black", linewidth=1.2)
    ax.bar(x + bar_w/2, dram_vals, bar_w, label="DRAM BW",
           color="#ED7D31", edgecolor="black", linewidth=1.2)

    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in batch_sizes], fontsize=12)
    ax.set_xlabel("Batch Size", fontweight="bold", fontsize=13)
    total_cache = (u + L1_PER_CORE_KB) * TOTAL_CORES / 1024
    ax.set_title(f"L2={u} KB/core\n(Total cache={total_cache:.0f} MB)",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    if col == 0:
        ax.set_ylabel("Utilization (%)", fontsize=14, fontweight="bold")
        ax.legend(fontsize=12, frameon=True, edgecolor="black", fancybox=False)

fig2.suptitle(title_str, fontsize=14, fontweight="bold", y=1.01)
fig2.tight_layout(rect=[0, 0.02, 1, 1])
out2 = f"{OUTDIR}/vgg_util_sweep.pdf"
fig2.savefig(out2, format="pdf", bbox_inches="tight")
plt.close()
print(f"Saved: {out2}")