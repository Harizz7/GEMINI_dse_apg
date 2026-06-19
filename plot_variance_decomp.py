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

CSV_PATH  = "sweep_spm_numeric.csv"
OUT_DIR   = "plots/edmc"
os.makedirs(OUT_DIR, exist_ok=True)

GROUP_COLS = ["mac_dim", "bw_dram", "bw_noc", "ul3_kb", "io_type", "pkg"]
USECOLS    = GROUP_COLS + ["energy_pJ", "delay_ns"]
ANNOT_P    = 75   # percentile zone: bottom P% of samples per group

print("Loading data...")
df = pd.read_csv(CSV_PATH, usecols=USECOLS, engine="c")
df["energy_J"] = df["energy_pJ"] * 1e-12
df["delay_s"]  = df["delay_ns"]  * 1e-9
df["edp"]      = df["energy_J"] * df["delay_s"]

###############################################################################
# σ/μ per HW config group
###############################################################################

def get_maxmin(metric_col):
    grp = df.groupby(GROUP_COLS)[metric_col]
    return (grp.max() / grp.min()).values

NBINS = 20

grp = df.groupby(GROUP_COLS)

ratios = {
    "E": get_maxmin("energy_J"),
    "D":  get_maxmin("delay_s"),
    "EDP":    get_maxmin("edp"),
}

styles = {
    "E": dict(linestyle="solid",  marker=None, linewidth=1.2),
    "D":  dict(linestyle="dashed",   marker=None, linewidth=1.2),
    "EDP":    dict(linestyle="dashdot",  marker=None, linewidth=1.2)
}

print("\nGenerating plot...")
fig, ax = plt.subplots(figsize=(3, 2.5))

all_vals = np.concatenate(list(ratios.values()))
edges = np.linspace(all_vals.min(), all_vals.max(), NBINS + 1)
centers = (edges[:-1] + edges[1:]) / 2

for label, vals in ratios.items():
    counts, _ = np.histogram(vals, bins=edges)
    med = np.median(vals)
    legend_label = rf"{label} ($\tilde{{x}}$={med:.2f})"
    ax.plot(centers, counts, label=legend_label, color="black", **styles[label])

ax.set_title("ResNet-50", fontweight="bold")
# ax.set_xlabel(r"$max/min$", fontweight="bold")
ax.set_xlabel(r"Range = $max/min$", fontweight="bold")
ax.set_ylabel("Count", fontweight="bold")
ax.legend(fontsize=10)

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "maxmin_histogram.pdf")
plt.savefig(out_path, bbox_inches="tight")
plt.close(fig)
print(f"Saved → {out_path}")
