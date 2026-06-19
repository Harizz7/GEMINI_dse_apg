import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from tqdm import tqdm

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

CSV_PATH = "sweep_spm_numeric.csv"   # pre-stripped: cut -d',' -f1-10 sweep_spm_dataset.csv > sweep_spm_numeric.csv
OUT_DIR = "plots/edmc"
os.makedirs(OUT_DIR, exist_ok=True)

USECOLS = ["energy_pJ", "delay_ns", "mc_cost_usd"]
CHUNKSIZE = 100_000
NBINS = 10000
ANNOT_P = 50   # percentile for inset and μ/σ annotation; change here to update everywhere

###############################################################################
# PASS 1: mean, variance, min, max
###############################################################################

print("PASS 1/2: Computing statistics...")

n = 0
sum_x = 0.0
sum_x2 = 0.0

xmin = np.inf
xmax = -np.inf

reader = pd.read_csv(
    CSV_PATH,
    usecols=USECOLS,
    chunksize=CHUNKSIZE,
    engine="c",
)

for chunk in tqdm(reader, desc="Pass 1", unit="chunk"):

    edmc = (
        chunk["energy_pJ"].to_numpy(np.float64, copy=False)
        * chunk["delay_ns"].to_numpy(np.float64, copy=False)
        * chunk["mc_cost_usd"].to_numpy(np.float64, copy=False)
        * 1e-12 * 1e-9
    )

    n += edmc.size
    sum_x += edmc.sum(dtype=np.float64)
    sum_x2 += np.dot(edmc, edmc)

    xmin = min(xmin, edmc.min())
    xmax = max(xmax, edmc.max())

mu = sum_x / n
var = sum_x2 / n - mu * mu
sigma = np.sqrt(var)

plot_lo = max(xmin, mu - 3 * sigma)
plot_hi = mu + 3 * sigma

print(f"Rows processed : {n:,}")
print(f"Mean           : {mu:.6e}")
print(f"Std dev        : {sigma:.6e}")
print(f"Data range     : [{xmin:.6e}, {xmax:.6e}]")
print(f"Plot range     : [{plot_lo:.6e}, {plot_hi:.6e}]")

###############################################################################
# PASS 2: histogram
###############################################################################

print("PASS 2/2: Building histogram...")

edges = np.linspace(plot_lo, plot_hi, NBINS + 1)
hist = np.zeros(NBINS, dtype=np.int64)

reader = pd.read_csv(
    CSV_PATH,
    usecols=USECOLS,
    chunksize=CHUNKSIZE,
    engine="c",
)

for chunk in tqdm(reader, desc="Pass 2", unit="chunk"):

    edmc = (
        chunk["energy_pJ"].to_numpy(np.float64, copy=False)
        * chunk["delay_ns"].to_numpy(np.float64, copy=False)
        * chunk["mc_cost_usd"].to_numpy(np.float64, copy=False)
        * 1e-12 * 1e-9
    )

    counts, _ = np.histogram(edmc, bins=edges)
    hist += counts

# Compute P{ANNOT_P} cutoff from histogram CDF
hist_total = hist.sum()
cdf = np.cumsum(hist) / hist_total
p_idx = min(np.searchsorted(cdf, ANNOT_P / 100), NBINS - 1)
p_val = edges[p_idx + 1]

print(f"P{ANNOT_P:<2d}            : {p_val:.6e}")

# μ and σ computed from histogram bins within [plot_lo, p_val] (bottom ANNOT_P% of data)
bin_centers = (edges[:-1] + edges[1:]) / 2
p_mask = edges[1:] <= p_val
n_p = hist[p_mask].sum()
mu_p    = np.sum(bin_centers[p_mask] * hist[p_mask]) / n_p
var_p   = np.sum(hist[p_mask] * (bin_centers[p_mask] - mu_p) ** 2) / n_p
sigma_p = np.sqrt(var_p)

print(f"mu_P{ANNOT_P}         : {mu_p:.6e}")
print(f"sigma_P{ANNOT_P}      : {sigma_p:.6e}")

###############################################################################
# PLOT
###############################################################################

print("Generating plot...")

fig, ax = plt.subplots(figsize=(4, 3))

ax.bar(
    edges[:-1],
    hist,
    width=np.diff(edges),
    align="edge",
    color="black",
    edgecolor="black",
)

ax.set_title("ResNet-50", fontweight="bold")
ax.set_xlabel(r"$E \cdot D \cdot MC$ (J$\cdot$s$\cdot$\$)", fontweight="bold")
ax.set_ylabel("Count", fontweight="bold")

ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

annotation = (
    rf"$\mu_{{P{ANNOT_P}}} = {mu_p:.1f}$" + "\n" +
    rf"$\sigma_{{P{ANNOT_P}}} = {sigma_p:.1f}$"
)

ax.text(
    0.97,
    0.97,
    annotation,
    transform=ax.transAxes,
    ha="right",
    va="top",
    fontsize=14,
    fontweight="bold"
)

# Inset: min to P{ANNOT_P}
axins = ax.inset_axes([0.18, 0.26, 0.48, 0.52])
axins.bar(
    edges[:-1][p_mask],
    hist[p_mask],
    width=np.diff(edges)[p_mask],
    align="edge",
    color="black",
    edgecolor="black",
)
axins.set_title(f"P{ANNOT_P}", fontsize=14, fontweight="bold")
axins.set_xlim(plot_lo, p_val)
axins.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
axins.tick_params(labelsize=12)

# Force a tick at the leftmost value (plot_lo) in .1f format
auto_ticks = axins.get_xticks()
auto_ticks = auto_ticks[(auto_ticks > plot_lo) & (auto_ticks < p_val)]
axins.set_xticks(np.concatenate([[plot_lo], auto_ticks, [p_val]]))
axins.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter("%.1f"))

plt.tight_layout()

out_path = os.path.join(
    OUT_DIR,
    "edmc_histogram.pdf"
)

plt.savefig(
    out_path,
    bbox_inches="tight",
)

plt.close(fig)

print(f"Saved → {out_path}")