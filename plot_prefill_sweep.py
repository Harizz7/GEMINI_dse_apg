import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.ticker import ScalarFormatter
import subprocess

FREQ_HZ     = 1e9
PREFILL_LEN = 2048
TOTAL_CORES = 16
OUTDIR      = "./results_apg"
SYSTEM_TOPS = 128
BINARY     = "./build/stschedule"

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
    "font.size": 16,
})

L1_L2_per_core_kb = 8 + 4 + 2 + 28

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

# ── Load each model's CSV ─────────────────────────────────────────────────────
for model in N_LAYERS.keys():
    csv_path = f"{OUTDIR}/{model}_results.csv"
    try:
        df_all = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"Skipping {model} — {csv_path} not found")
        continue

    df_all = df_all[df_all["system_tops"] == SYSTEM_TOPS].copy()

    batch_sizes = sorted(df_all["batch"].unique())
    ubuf_sizes  = sorted(df_all["ubuf_kb"].unique())
    n_batch     = len(batch_sizes)

    # total_cache_mb = [(u + L1_L2_per_core_kb) * TOTAL_CORES / 1024 for u in ubuf_sizes]
    total_cache_mb = [(u) * TOTAL_CORES / 1024 for u in ubuf_sizes]
    # total_cache_mb = [(u + L1_L2_per_core_kb) * 16 / 1024 for u in ubuf_sizes]
    xtick_labels   = [f"{v:.0f}" for v in total_cache_mb]
    x = np.arange(len(ubuf_sizes))
    width = 0.45

    fig, axes = plt.subplots(1, n_batch, figsize=(5*n_batch, 4.0))
    if n_batch == 1:
        axes = [axes]

    bar_handles = None

    for col, bb in enumerate(batch_sizes):
        df_b = df_all[df_all["batch"] == bb].copy()
        # mark failed rows
        for c in ["total_energy_pJ","total_latency_cycles"] + COMPONENTS:
            df_b[c] = pd.to_numeric(df_b[c], errors="coerce")

        ax_e = axes[col]
        ax_t = ax_e.twinx()

        # track valid/invalid per ubuf
        valid_mask = []
        for u in ubuf_sizes:
            row = df_b[df_b["ubuf_kb"] == u]
            valid_mask.append(len(row) > 0 and not row["total_energy_pJ"].isna().all())

        # For valid rows, derive metrics
        df_valid = df_b.dropna(subset=["total_energy_pJ"]).copy()
        if len(df_valid) > 0:
            df_valid = derive(df_valid, model, bb)

        # Stacked bars — only for valid ubuf sizes
        bottoms = np.zeros(len(ubuf_sizes))
        bars = []
        jpt_vals = []
        tps_vals = []

        for i, u in enumerate(ubuf_sizes):
            if not valid_mask[i]:
                jpt_vals.append(None)
                tps_vals.append(None)
                continue
            row = df_valid[df_valid["ubuf_kb"] == u]
            if len(row) == 0:
                jpt_vals.append(None)
                tps_vals.append(None)
                continue
            jpt_vals.append(float(row["mJ_per_token"].values[0]))
            tps_vals.append(float(row["tokens_per_s"].values[0]))

        # Draw bars component by component
        for ci, (c, label, color) in enumerate(zip(COMPONENTS, COMP_LABELS, COMP_COLORS)):
            heights = []
            for i, u in enumerate(ubuf_sizes):
                if not valid_mask[i]:
                    heights.append(0)
                    continue
                row = df_valid[df_valid["ubuf_kb"] == u]
                if len(row) == 0:
                    heights.append(0)
                    continue
                frac = float(row[c+"_frac"].values[0])
                jpt  = float(row["mJ_per_token"].values[0])
                heights.append(frac * jpt)
            b = ax_e.bar(x, heights, width, bottom=bottoms,
                         label=label, color=color,
                         edgecolor="black", linewidth=1.5)
            if bar_handles is None or ci >= len(bar_handles if bar_handles else []):
                if bars is not None:
                    bars.append(b)
            bottoms += np.array(heights)

        if bar_handles is None and bars:
            bar_handles = bars

        bar_tops = bottoms.copy()

        # OOM labels for invalid points
        e_ymax_est = max([v for v in jpt_vals if v is not None], default=1.0)
        for i, u in enumerate(ubuf_sizes):
            if not valid_mask[i]:
                ax_e.text(x[i], e_ymax_est * 0.05, "OOM",
                          ha="center", va="bottom",
                          fontsize=14, color=OOM_COLOR, fontweight="bold")

        # Line for valid points only
        x_valid = [x[i] for i, v in enumerate(valid_mask) if v and tps_vals[i] is not None]
        y_valid = [tps_vals[i] for i, v in enumerate(valid_mask) if v and tps_vals[i] is not None]
        if x_valid:
            ax_t.plot(x_valid, y_valid, marker="o", linewidth=2, color=LINE_COLOR, zorder=5)

        # Ratio annotations
        jpt_base = next((v for v in jpt_vals if v is not None), None)
        tps_base = next((v for v in tps_vals if v is not None), None)

        e_ymin, e_ymax = ax_e.get_ylim()
        ax_e.set_ylim(e_ymin, e_ymax * 1.05)
        t_ymin, t_ymax = ax_t.get_ylim()
        ax_t.set_ylim(t_ymin, t_ymax * 1.05)

        for i, (jv, tv) in enumerate(zip(jpt_vals, tps_vals)):
            # if jv is not None and jpt_base is not None and (i==len(jpt_vals)-1 or i==0):
            #     ax_e.text(x[i], bar_tops[i], f"{jv/jpt_base:.2f}x",
            #               ha="center", va="bottom",
            #               fontsize=16, color="black", fontweight="bold")
            if tv is not None and tps_base is not None:
                ax_t.text(x[i], tv*1.02, f"{tv/tps_base:.2f}x",
                          ha="center", va="bottom",
                          fontsize=16, color=LINE_COLOR, fontweight="bold")

        # Formatting
        ax_e.set_xticks(x)
        ax_e.set_xticklabels(xtick_labels, fontsize=14)
        ax_e.set_xlabel("L2 Cache Size (MB)", fontweight="bold", fontsize=14)
        ax_e.set_title(f"Batch size = {bb}", fontsize=16, fontweight="bold")
        ax_e.grid(axis="y", linestyle="--", alpha=0.3)
        ax_e.yaxis.set_major_formatter(make_formatter())

        if col == 0:
            ax_e.set_ylabel("mJ / token", fontsize=16, fontweight="bold")
        else:
            ax_e.set_ylabel("")

        if col == n_batch - 1:
            ax_t.set_ylabel("Tokens / s", fontsize=16, fontweight="bold", color=LINE_COLOR)
        else:
            ax_t.set_ylabel("")

        ax_t.tick_params(axis="y", colors=LINE_COLOR)
        ax_t.spines["right"].set_color(LINE_COLOR)
        ax_t.yaxis.set_major_formatter(make_formatter())

    # Shared legend
    if bar_handles:
        handles = [b.patches[0] for b in bar_handles]
        fig.legend(handles, COMP_LABELS,
                   loc="lower center",
                   ncol=len(COMP_LABELS),
                   fontsize=16,
                   frameon=True,
                   edgecolor="black",
                   fancybox=False,
                   bbox_to_anchor=(0.5, -0.05))

    fig.suptitle(MODEL_DISPLAY[model], fontsize=18, fontweight="bold", y=0.93, color="magenta")
    fig.tight_layout(rect=[0, 0.02, 1, 1], w_pad=0.3)
    # fig.tight_layout()

    out_pdf = f"{OUTDIR}/{model}_prefill_sweep.pdf"
    plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
    # ── Utilization figure ────────────────────────────────────────────────
    fig2, axes2 = plt.subplots(1, n_batch, figsize=(5*n_batch, 4.0))
    if n_batch == 1:
        axes2 = [axes2]

    for col, bb in enumerate(batch_sizes):
        df_b = df_all[df_all["batch"] == bb].copy()
        for c in ["compute_util","dram_bw_util"]:
            df_b[c] = pd.to_numeric(df_b[c], errors="coerce")

        ax = axes2[col]
        comp_vals = []
        dram_vals = []
        for u in ubuf_sizes:
            row = df_b[df_b["ubuf_kb"] == u]
            comp_vals.append(float(row["compute_util"].values[0]) if len(row)>0 and not row["compute_util"].isna().all() else 0.0)
            dram_vals.append(float(row["dram_bw_util"].values[0]) if len(row)>0 and not row["dram_bw_util"].isna().all() else 0.0)

        bar_w = 0.35
        ax.bar(x - bar_w/2, comp_vals, bar_w, label="Compute util", color="#5B9BD5", edgecolor="black", linewidth=1.2)
        ax.bar(x + bar_w/2, dram_vals, bar_w, label="DRAM BW util", color="#ED7D31", edgecolor="black", linewidth=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels, fontsize=14)
        ax.set_xlabel("L2 Cache Size (MB)", fontweight="bold", fontsize=14)
        ax.set_title(f"Batch size = {bb}", fontsize=16, fontweight="bold")
        ax.set_ylabel("Utilization (%)", fontsize=14, fontweight="bold") if col==0 else None
        ax.set_ylim(0, 110)
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        if col == 0:
            ax.legend(fontsize=13, frameon=True, edgecolor="black", fancybox=False)

    fig2.suptitle(MODEL_DISPLAY[model], fontsize=18, fontweight="bold", y=0.93, color="magenta")
    fig2.tight_layout(rect=[0, 0.02, 1, 1], w_pad=0.3)
    out_util = f"{OUTDIR}/{model}_prefill_util.pdf"
    fig2.savefig(out_util, format="pdf", bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved: {out_util}")

    # ── Average Power + Power Density figure ─────────────────────────────────
    # Pre-compute area for each ubuf_kb by re-running the binary
    XCUT = 2; YCUT = 2; NUM_CHIPLETS = XCUT * YCUT
    SIMBA_NOC_BW = 32; SIMBA_NOP_BW = 32
    TECH=12; MM=0; NN=1; XX=4; YY=4; SS=1; BB=1; RR=1; FF=1
    DDR="GDDR6X"; DRAM_BW=32; MAC_DIM=1024
    PKG="SI"; IO="UCIe"

    def get_area(out_str, key):
        for line in out_str.splitlines():
            if f"[AREA] {key}=" in line:
                return float(line.split("=")[1])
        return 0.0

    area_per_ubuf = {}   # ubuf_kb -> total_system_mm2
    for u in ubuf_sizes:
        cmd = (
            f"{TECH} {MM} {NN} {XX} {YY} {SS} {BB} {RR} {FF} "
            f"{XCUT} {YCUT} {PKG} {IO} {SIMBA_NOC_BW} "
            f"{DDR} {DRAM_BW} {SIMBA_NOP_BW} {MAC_DIM} {u} 0"
        )
        out_area = subprocess.run(
            f"echo '{cmd}' | {BINARY}",
            shell=True, capture_output=True, text=True
        ).stdout
        area_per_ubuf[u] = get_area(out_area, "total_system_mm2")
        print(f"  Area for ubuf={u} KB : {area_per_ubuf[u]:.1f} mm²")

    fig3, axes3 = plt.subplots(1, n_batch, figsize=(5*n_batch, 4.0))
    if n_batch == 1:
        axes3 = [axes3]

    pwr_bar_handles = None

    for col, bb in enumerate(batch_sizes):
        df_b = df_all[df_all["batch"] == bb].copy()
        for c in ["total_energy_pJ", "total_latency_cycles"] + COMPONENTS:
            df_b[c] = pd.to_numeric(df_b[c], errors="coerce")

        df_valid = df_b.dropna(subset=["total_energy_pJ"]).copy()
        df_valid["layer_time_s"] = df_valid["total_latency_cycles"] / FREQ_HZ

        ax_p = axes3[col]
        ax_pd = ax_p.twinx()   # right y-axis: power density

        valid_mask = []
        for u in ubuf_sizes:
            row = df_b[df_b["ubuf_kb"] == u]
            valid_mask.append(len(row) > 0 and not row["total_energy_pJ"].isna().all())

        bottoms_p      = np.zeros(len(ubuf_sizes))
        pwr_bars       = []
        total_pwr_vals = []

        for ci, (c, label, color) in enumerate(zip(COMPONENTS, COMP_LABELS, COMP_COLORS)):
            heights = []
            for i, u in enumerate(ubuf_sizes):
                if not valid_mask[i]:
                    heights.append(0)
                    continue
                row = df_valid[df_valid["ubuf_kb"] == u]
                if len(row) == 0:
                    heights.append(0)
                    continue
                comp_pJ    = float(row[c].values[0])
                layer_time = float(row["layer_time_s"].values[0])
                heights.append(comp_pJ * 1e-12 / layer_time)   # W
            b = ax_p.bar(x, heights, width, bottom=bottoms_p,
                         label=label, color=color,
                         edgecolor="black", linewidth=1.5)
            pwr_bars.append(b)
            bottoms_p += np.array(heights)

        # total power per ubuf
        for i, u in enumerate(ubuf_sizes):
            if not valid_mask[i]:
                total_pwr_vals.append(None)
                continue
            row = df_valid[df_valid["ubuf_kb"] == u]
            if len(row) == 0:
                total_pwr_vals.append(None)
                continue
            total_pJ   = float(row["total_energy_pJ"].values[0])
            layer_time = float(row["layer_time_s"].values[0])
            total_pwr_vals.append(total_pJ * 1e-12 / layer_time)   # W

        # Power density line: mW/mm²
        pd_vals = []
        for i, u in enumerate(ubuf_sizes):
            if not valid_mask[i] or total_pwr_vals[i] is None:
                pd_vals.append(None)
                continue
            area_mm2 = area_per_ubuf.get(u, None)
            if area_mm2 and area_mm2 > 0:
                pd_vals.append(total_pwr_vals[i] * 1e3 / area_mm2)  # mW/mm²
            else:
                pd_vals.append(None)

        # OOM labels
        p_ymax_est = max([v for v in total_pwr_vals if v is not None], default=1.0)
        for i, u in enumerate(ubuf_sizes):
            if not valid_mask[i]:
                ax_p.text(x[i], p_ymax_est * 0.05, "OOM",
                          ha="center", va="bottom",
                          fontsize=14, color=OOM_COLOR, fontweight="bold")

        # Annotate total power on top of each bar
        p_ymin, p_ymax = ax_p.get_ylim()
        ax_p.set_ylim(p_ymin, p_ymax * 1.18)
        for i, tv in enumerate(total_pwr_vals):
            if tv is not None:
                ax_p.text(x[i], bottoms_p[i] + p_ymax * 0.01,
                          f"{tv:.2f} W",
                          ha="center", va="bottom",
                          fontsize=13, color="black", fontweight="bold")

        # Plot power density on right axis
        x_pd = [x[i] for i, v in enumerate(pd_vals) if v is not None]
        y_pd = [v    for v in pd_vals if v is not None]
        if x_pd:
            ax_pd.plot(x_pd, y_pd, marker="o", linewidth=2, color=LINE_COLOR, zorder=5)
            pd_ymin, pd_ymax = ax_pd.get_ylim()
            ax_pd.set_ylim(pd_ymin, pd_ymax * 1.18)
            # for xi, yi in zip(x_pd, y_pd):
            #     ax_pd.text(xi, yi * 1.02, f"{yi:.2f}",
            #               ha="center", va="bottom",
            #               fontsize=12, color=LINE_COLOR, fontweight="bold")

        ax_p.set_xticks(x)
        ax_p.set_xticklabels(xtick_labels, fontsize=14)
        ax_p.set_xlabel("L2 Cache Size (MB)", fontweight="bold", fontsize=14)
        ax_p.set_title(f"Batch size = {bb}", fontsize=16, fontweight="bold")
        ax_p.grid(axis="y", linestyle="--", alpha=0.3)
        ax_p.yaxis.set_major_formatter(make_formatter())
        if col == 0:
            ax_p.set_ylabel("Average Power (W)", fontsize=16, fontweight="bold")

        if col == n_batch - 1:
            ax_pd.set_ylabel("Power Density (mW/mm²)", fontsize=16,
                             fontweight="bold", color=LINE_COLOR)
        else:
            ax_pd.set_ylabel("")
        ax_pd.tick_params(axis="y", colors=LINE_COLOR)
        ax_pd.spines["right"].set_color(LINE_COLOR)
        ax_pd.yaxis.set_major_formatter(make_formatter())

        if pwr_bar_handles is None and pwr_bars:
            pwr_bar_handles = pwr_bars

    if pwr_bar_handles:
        handles_p = [b.patches[0] for b in pwr_bar_handles]
        fig3.legend(handles_p, COMP_LABELS,
                    loc="lower center",
                    ncol=len(COMP_LABELS),
                    fontsize=16,
                    frameon=True,
                    edgecolor="black",
                    fancybox=False,
                    bbox_to_anchor=(0.5, -0.05))

    fig3.suptitle(MODEL_DISPLAY[model], fontsize=18, fontweight="bold", y=0.93, color="magenta")
    fig3.tight_layout(rect=[0, 0.02, 1, 1], w_pad=0.3)
    out_pwr = f"{OUTDIR}/{model}_prefill_power.pdf"
    fig3.savefig(out_pwr, format="pdf", bbox_inches="tight")
    plt.close(fig3)
    print(f"Saved: {out_pwr}")
    # ─────────────────────────────────────────────────────────────────────
    
    plt.close(fig)
    print(f"Saved: {out_pdf}")