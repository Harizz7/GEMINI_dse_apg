import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Config ───────────────────────────────────────────────────────────────────
FREQ_HZ     = 1e9
PREFILL_LEN = 512
N_BLOCKS    = 48
TOTAL_CORES = 36
RESULTS_CSV = "./results_apg/results.csv"
OUT_PDF     = "./results_apg/prefill_sweep.pdf"

COMPONENTS      = ["mac_pJ","buf_pJ","ubuf_pJ","noc_pJ","nop_pJ","dram_pJ"]
COMP_LABELS     = ["MAC","L1 cache","L2 cache","NoC","NoP","DRAM"]
COMP_COLORS = ["#7FA6D6", "#8BC79A", "#F2A7B8", "#A79BCF", "#D8C58A", "#8CC7D9"]
LINE_COLOR      = "#D62728"
BAR_ANNOT_COLOR = "black"

plt.rcParams["font.family"]      = "serif"
plt.rcParams["font.serif"]       = ["Times New Roman","Times","DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "dejavuserif"
plt.rcParams["font.size"]        = 16

# ── Load ─────────────────────────────────────────────────────────────────────
df = pd.read_csv(RESULTS_CSV)
df = df.sort_values(["batch","ubuf_kb"]).reset_index(drop=True)

batch_sizes = sorted(df["batch"].unique())
ubuf_sizes  = sorted(df["ubuf_kb"].unique())
n_batch     = len(batch_sizes)

total_cache_mb = [u * TOTAL_CORES / 1024 for u in ubuf_sizes]
xtick_labels   = [f"{v:.0f} MB" for v in total_cache_mb]

# ── Derived ──────────────────────────────────────────────────────────────────
df["total_latency_cycles_full"] = df["total_latency_cycles"] * N_BLOCKS
df["total_energy_pJ_full"]      = df["total_energy_pJ"]      * N_BLOCKS
df["total_time_s"]              = df["total_latency_cycles_full"] / FREQ_HZ
df["num_tokens"]                = df["batch"] * PREFILL_LEN
df["tokens_per_s"]              = df["num_tokens"] / df["total_time_s"]
df["total_energy_J"]            = df["total_energy_pJ_full"] * 1e-12
df["J_per_token"]               = df["total_energy_J"] / df["num_tokens"]

for c in COMPONENTS:
    df[c+"_frac"] = df[c] / df["total_energy_pJ"]

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, n_batch, figsize=(5*n_batch, 6))
if n_batch == 1:
    axes = [axes]

x     = np.arange(len(ubuf_sizes))
width = 0.55

bar_handles = None
ax_t_list   = []

for col, bb in enumerate(batch_sizes):
    sub  = df[df["batch"]==bb].sort_values("ubuf_kb")
    ax_e = axes[col]
    ax_t = ax_e.twinx()
    ax_t_list.append(ax_t)

    # ── Stacked bars ──────────────────────────────────────────────────────────
    bottoms = np.zeros(len(ubuf_sizes))
    bars = []
    for c, label, color in zip(COMPONENTS, COMP_LABELS, COMP_COLORS):
        heights = (sub[c+"_frac"] * sub["J_per_token"]).values
        b = ax_e.bar(x, heights, width, bottom=bottoms,
                     label=label, color=color,
                     edgecolor="black", linewidth=1.0)
        bars.append(b)
        bottoms += heights

    if bar_handles is None:
        bar_handles = bars

    jpt_vals = sub["J_per_token"].values
    jpt_base = jpt_vals[0]
    bar_tops = bottoms.copy()   # final bar tops after all components

    # ── Line: tokens/s ────────────────────────────────────────────────────────
    tps_vals = sub["tokens_per_s"].values
    tps_base = tps_vals[0]
    ax_t.plot(x, tps_vals, marker="o", linewidth=2, color=LINE_COLOR, zorder=5)

    # ── Axes formatting ───────────────────────────────────────────────────────
    ax_e.set_xticks(x)
    ax_e.set_xticklabels(xtick_labels, fontsize=16)
    ax_e.set_xlabel("Total system cache", fontweight="bold", fontsize=16)
    ax_e.set_title(f"Batch = {bb}", fontsize=16, fontweight="bold")
    ax_e.grid(axis="y", linestyle="--", alpha=0.3)
    ax_e.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2e'))

    if col == 0:
        ax_e.set_ylabel("J / token", fontsize=16, fontweight="bold")
    else:
        ax_e.set_ylabel("")
        ax_e.tick_params(axis="y", labelleft=False)

    ax_t.set_ylabel("Tokens / s" if col == n_batch-1 else "",
                    fontsize=16, fontweight="bold", color=LINE_COLOR)
    ax_t.tick_params(axis="y", colors=LINE_COLOR)
    # for label in ax_e.get_yticklabels():
    #     label.set_fontweight("bold")
    
    # for label in ax_t.get_yticklabels():
    #     label.set_fontweight("bold")
    ax_t.spines["right"].set_color(LINE_COLOR)
    ax_t.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1f'))
    if col < n_batch - 1:
        ax_t.tick_params(axis="y", labelright=False)

    # ── Extend ylims to fit annotations, then annotate ────────────────────────
    # Bar axis: extend top by 20% to fit text above bars
    e_ymin, e_ymax = ax_e.get_ylim()
    ax_e.set_ylim(e_ymin, e_ymax * 1.05)

    # Tokens/s axis: extend top by 20%
    t_ymin, t_ymax = ax_t.get_ylim()
    ax_t.set_ylim(t_ymin, t_ymax * 1.05)

    # Annotate bars (J/token ratios) — now safely inside extended ylim
    for i, (val, top) in enumerate(zip(jpt_vals, bar_tops)):
        ratio = val / jpt_base
        ax_e.text(x[i], top, f"{ratio:.2f}x",
                  ha="center", va="bottom",
                  fontsize=16, color=BAR_ANNOT_COLOR, fontweight="bold")

    # Annotate line (tokens/s ratios)
    for i, val in enumerate(tps_vals):
        ratio = val / tps_base
        ax_t.text(x[i], val, f"{ratio:.2f}x",
                  ha="center", va="bottom",
                  fontsize=16, color=LINE_COLOR, fontweight="bold")

# ── Shared legend — placed below figure, pushed far enough to avoid overlap ───
handles = [b.patches[0] for b in bar_handles]
fig.legend(handles, COMP_LABELS,
           loc="lower center",
           ncol=len(COMP_LABELS),
           fontsize=16,
           frameon=True,
           edgecolor="black",
           fancybox=False,
           bbox_to_anchor=(0.5, 0.0))

fig.tight_layout(rect=[0, 0.08, 1, 1])   # reserve 8% at bottom for legend
plt.savefig(OUT_PDF, format="pdf", bbox_inches="tight")
print(f"Saved: {OUT_PDF}")