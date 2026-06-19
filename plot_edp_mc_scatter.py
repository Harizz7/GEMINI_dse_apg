import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family":       "STIXGeneral",
    "mathtext.fontset":  "stix",
    "font.size":          16,
    "axes.titlesize":     16,
    "axes.labelsize":     16,
    "xtick.labelsize":    16,
    "ytick.labelsize":    16,
    "legend.fontsize":    16,
    "pdf.fonttype":       42,
    "ps.fonttype":        42,
})

CSV_PATH = "sweep_spm_numeric.csv"
OUT_DIR  = "plots/edmc"
os.makedirs(OUT_DIR, exist_ok=True)

USECOLS = ["energy_pJ", "delay_ns", "mc_cost_usd"]

print("Loading data...")
df  = pd.read_csv(CSV_PATH, usecols=USECOLS, engine="c")
edp = (df["energy_pJ"].to_numpy(np.float64)
       * df["delay_ns"].to_numpy(np.float64)
       * 1e-12 * 1e-9)          # J·s
mc  = df["mc_cost_usd"].to_numpy(np.float64)   # $
del df

print(f"Rows     : {len(edp):,}")
print(f"EDP range: [{edp.min():.4e}, {edp.max():.4e}]")
print(f"MC range : [{mc.min():.4f}, {mc.max():.4f}]")

###############################################################################
# PLOT
###############################################################################

print("Generating plot...")

fig, ax = plt.subplots(figsize=(4, 3))

ax.scatter(
    mc, edp,
    s=0.5,
    color="black",
    alpha=0.05,
    linewidths=0,
    rasterized=True,
)

ax.set_title("ResNet-50", fontweight="bold")
ax.set_xlabel(r"$MC$ (\$)", fontweight="bold")
ax.set_ylabel(r"$EDP$ (J$\cdot$s)", fontweight="bold")

ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

# Inset: MC <= 100$
MC_INSET_MAX = 100
mask_ins = mc <= MC_INSET_MAX
axins = ax.inset_axes([0.60, 0.45, 0.25, 0.35])
axins.scatter(
    mc[mask_ins], edp[mask_ins],
    s=0.5,
    color="black",
    alpha=0.05,
    linewidths=0,
    rasterized=True,
)
axins.set_title(f"MC ≤ \${MC_INSET_MAX}", fontsize=14, fontweight="bold")
axins.tick_params(labelsize=12)
ins_edp = edp[mask_ins]
iy_min, iy_max = ins_edp.min(), ins_edp.max()
axins.set_yticks([iy_min, iy_max])
axins.set_ylim(iy_min, iy_max)
axins.yaxis.set_major_formatter(mpl.ticker.ScalarFormatter(useMathText=True))
axins.yaxis.get_major_formatter().set_powerlimits((0, 0))
for y in [iy_min, iy_max]:
    axins.axhline(y, color="black", linewidth=0.6, linestyle="dotted")

plt.tight_layout()

out_path = os.path.join(OUT_DIR, "edp_mc_scatter.pdf")
plt.savefig(out_path, bbox_inches="tight")
plt.close(fig)

print(f"Saved → {out_path}")
