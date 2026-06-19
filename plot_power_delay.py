import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.family":       "STIXGeneral",
    "mathtext.fontset":  "stix",
    "font.size":         16,
    "axes.titlesize":    16,
    "axes.labelsize":    16,
    "xtick.labelsize":   16,
    "ytick.labelsize":   16,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
})

CSV_PATH = "sweep_spm_numeric.csv"
OUT_DIR  = "plots/edmc"
os.makedirs(OUT_DIR, exist_ok=True)

USECOLS = ["energy_pJ", "delay_ns"]

print("Loading data...")
df    = pd.read_csv(CSV_PATH, usecols=USECOLS, engine="c")
delay = df["delay_ns"].to_numpy(np.float64) * 1e-9          # s
power = (df["energy_pJ"].to_numpy(np.float64) * 1e-12) / delay  # W
del df

print(f"Rows        : {len(delay):,}")
print(f"Power range : [{power.min():.4e}, {power.max():.4e}] W")
print(f"Delay range : [{delay.min():.4e}, {delay.max():.4e}] s")

###############################################################################
# PLOT
###############################################################################

print("Generating plot...")

fig, ax = plt.subplots(figsize=(4, 3))

ax.scatter(
    power, delay,
    s=0.5,
    color="black",
    alpha=0.05,
    linewidths=0,
    rasterized=True,
)

ax.set_title("ResNet-50", fontweight="bold")
ax.set_xlabel(r"Power (W)", fontweight="bold")
ax.set_ylabel(r"Delay (s)", fontweight="bold")

# Inset: power < 100 W
POWER_INSET_MAX = 30
mask_ins = power <= POWER_INSET_MAX
axins = ax.inset_axes([0.60, 0.45, 0.30, 0.40])
axins.scatter(
    power[mask_ins], delay[mask_ins],
    s=0.5,
    color="black",
    alpha=0.05,
    linewidths=0,
    rasterized=True,
)
axins.set_title(f"Power ≤ {POWER_INSET_MAX} W", fontsize=14, fontweight="bold")
axins.tick_params(labelsize=12)

# Y-axis: min, mid, max
ins_delay = delay[mask_ins]
ins_power = power[mask_ins]
iy_min, iy_max = ins_delay.min(), ins_delay.max()
ix_min, ix_max = ins_power.min(), ins_power.max()
axins.set_yticks([iy_min, (iy_min + iy_max) / 2, iy_max])
axins.set_ylim(iy_min, iy_max)
# axins.yaxis.get_major_formatter().set_powerlimits((0, 0))

# X-axis: min, mid, max
axins.set_xticks([ix_min, (ix_min + ix_max) / 2, ix_max])
axins.set_xlim(ix_min, ix_max)

plt.tight_layout()

out_path = os.path.join(OUT_DIR, "power_delay_scatter.pdf")
plt.savefig(out_path, bbox_inches="tight")
plt.close(fig)

print(f"Saved → {out_path}")
