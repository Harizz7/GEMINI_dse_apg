import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

FREQ_HZ     = 1e9
PREFILL_LEN = 512
OUTDIR      = "./results_apg_tps"
BINARY      = "./build/stschedule"

# ── System config (must match sweep script) ───────────────────────────────────
SYSTEM_TOPS = 32
DRAM_BW     = 32    # GB/s
NOP_BW      = 100   # GB/s
NOC_BW      = 68    # GB/s
UL3_KB      = 16384  # fixed ubuf per core KB
TOTAL_CORES = 16
L1_PER_CORE_KB = 8 + 4 + 2 + 28  # AL1+WL1+OL1+OL2

total_cache_mb = (UL3_KB + L1_PER_CORE_KB) * TOTAL_CORES / 1024

TITLE_STR = (
    f"{SYSTEM_TOPS} TOPS  |  "
    f"BW_D={DRAM_BW} GB/s  |  "
    f"BW_NoP={NOP_BW} GB/s  |  "
    f"BW_NoC={NOC_BW} GB/s  |  "
    f"C_cache={total_cache_mb:.0f} MB"
)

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

def derive(sub, model, batch):
    n = N_LAYERS[model]
    sub = sub.copy()
    sub["total_latency_full"]   = sub["total_latency_cycles"] * n
    sub["total_energy_pJ_full"] = sub["total_energy_pJ"] * n
    sub["total_time_s"]  = sub["total_latency_full"] / FREQ_HZ
    sub["num_tokens"]    = batch * PREFILL_LEN
    sub["tokens_per_s"]  = sub["num_tokens"] / sub["total_time_s"]
    sub["mJ_per_token"]  = sub["total_energy_pJ_full"] * 1e-9 / sub["num_tokens"]
    for c in COMPONENTS:
        sub[c+"_frac"] = sub[c] / sub["total_energy_pJ"]
    return sub

for model in N_LAYERS.keys():
    csv_path = f"{OUTDIR}/{model}_batch_sweep.csv"
    try:
        df_all = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Skipping {model} — {csv_path} not found")
        continue

    for c in ["total_energy_pJ","total_latency_cycles"] + COMPONENTS:
        df_all[c] = pd.to_numeric(df_all[c], errors="coerce")

    batch_sizes = sorted(df_all["batch"].unique())
    x     = np.arange(len(batch_sizes))
    width = 0.45

    fig, ax_e = plt.subplots(figsize=(7, 4.5))
    ax_t = ax_e.twinx()

    valid_mask = []
    for bb in batch_sizes:
        row = df_all[df_all["batch"] == bb]
        valid_mask.append(len(row) > 0 and not row["total_energy_pJ"].isna().all())

    jpt_vals = []
    tps_vals = []
    bottoms  = np.zeros(len(batch_sizes))
    bar_handles = []

    # derive per-batch
    derived = {}
    for bb in batch_sizes:
        row = df_all[df_all["batch"] == bb].copy()
        if row["total_energy_pJ"].isna().all():
            derived[bb] = None
        else:
            derived[bb] = derive(row, model, bb).iloc[0]

    for bb, vm in zip(batch_sizes, valid_mask):
        if not vm or derived[bb] is None:
            jpt_vals.append(None)
            tps_vals.append(None)
        else:
            jpt_vals.append(float(derived[bb]["mJ_per_token"]))
            tps_vals.append(float(derived[bb]["tokens_per_s"]))

    for ci, (c, label, color) in enumerate(zip(COMPONENTS, COMP_LABELS, COMP_COLORS)):
        heights = []
        for i, bb in enumerate(batch_sizes):
            if not valid_mask[i] or derived[bb] is None:
                heights.append(0)
            else:
                frac = float(derived[bb][c+"_frac"])
                jpt  = float(derived[bb]["mJ_per_token"])
                heights.append(frac * jpt)
        b = ax_e.bar(x, heights, width, bottom=bottoms,
                     label=label, color=color,
                     edgecolor="black", linewidth=1.5)
        bar_handles.append(b)
        bottoms += np.array(heights)

    # OOM labels
    e_ymax_est = max([v for v in jpt_vals if v is not None], default=1.0)
    for i, bb in enumerate(batch_sizes):
        if not valid_mask[i]:
            ax_e.text(x[i], e_ymax_est * 0.05, "OOM",
                      ha="center", va="bottom",
                      fontsize=13, color=OOM_COLOR, fontweight="bold")

    # tokens/s line
    x_valid = [x[i] for i, v in enumerate(valid_mask) if v and tps_vals[i] is not None]
    y_valid = [tps_vals[i] for i, v in enumerate(valid_mask) if v and tps_vals[i] is not None]
    if x_valid:
        ax_t.plot(x_valid, y_valid, marker="o", linewidth=2, color=LINE_COLOR, zorder=5)

    # ratio annotations on tokens/s line
    tps_base = next((v for v in tps_vals if v is not None), None)
    for i, tv in enumerate(tps_vals):
        if tv is not None and tps_base is not None:
            ax_t.text(x[i], tv * 1.02, f"{tv/tps_base:.2f}x",
                      ha="center", va="bottom",
                      fontsize=12, color=LINE_COLOR, fontweight="bold")

    ax_e.set_xticks(x)
    ax_e.set_xticklabels([str(b) for b in batch_sizes], fontsize=13)
    ax_e.set_xlabel("Batch Size", fontweight="bold", fontsize=13)
    ax_e.set_ylabel("mJ / token", fontsize=14, fontweight="bold")
    ax_t.set_ylabel("Tokens / s", fontsize=14, fontweight="bold", color=LINE_COLOR)
    ax_t.tick_params(axis="y", colors=LINE_COLOR)
    ax_t.spines["right"].set_color(LINE_COLOR)
    ax_e.yaxis.set_major_formatter(make_formatter())
    ax_t.yaxis.set_major_formatter(make_formatter())

    e_ymin, e_ymax = ax_e.get_ylim()
    ax_e.set_ylim(e_ymin, e_ymax * 1.12)
    t_ymin, t_ymax = ax_t.get_ylim()
    ax_t.set_ylim(t_ymin, t_ymax * 1.12)

    ax_e.grid(axis="y", linestyle="--", alpha=0.3)

    ax_e.set_title(f"{MODEL_DISPLAY[model]}\n{TITLE_STR}", fontsize=12, fontweight="bold")

    handles = [b.patches[0] for b in bar_handles]
    fig.legend(handles, COMP_LABELS,
               loc="lower center", ncol=len(COMP_LABELS),
               fontsize=12, frameon=True, edgecolor="black",
               fancybox=False, bbox_to_anchor=(0.5, -0.08))

    fig.tight_layout(rect=[0, 0.05, 1, 1])
    out_pdf = f"{OUTDIR}/{model}_prefill_batch.pdf"
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_pdf}")