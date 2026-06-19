import subprocess
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# ── Config ────────────────────────────────────────────────────────────────────
BINARY     = "./build/stschedule"
BW_VALUES  = [16, 32, 64, 128, 256]   # GB/s, NoC = NoP always

TECH=12; MM=0; NN=1; XX=6; YY=6; SS=1; BB=1; RR=1; FF=1
DDR="GDDR6X"; DRAM_BW=72; MAC_DIM=1024; UL3=1024
PKG="SI"; IO="UCIe"

# ── Matplotlib Style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 14,

    # PDF/Vector quality
    "pdf.fonttype": 42,
    "ps.fonttype": 42,

    # Cleaner hatches
    "hatch.linewidth": 0.8,
})

results = []

# for bw in BW_VALUES:

#     cmd = (
#         f"{TECH} {MM} {NN} {XX} {YY} {SS} {BB} {RR} {FF} "
#         f"{XCUT} {YCUT} {PKG} {IO} {bw} "
#         f"{DDR} {DRAM_BW} {bw} {MAC_DIM} {UL3} 0"
#     )

#     out = subprocess.run(
#         f"echo '{cmd}' | {BINARY}",
#         shell=True,
#         capture_output=True,
#         text=True
#     ).stdout

#     def get(key):
#         for line in out.splitlines():
#             if f"[AREA] {key}=" in line:
#                 return float(line.split("=")[1])
#         return 0.0

#     r = {
#         "bw":               bw,
#         "l1":               get("l1_mm2_per_chiplet")   * NUM_CHIPLETS,
#         "ul3":              get("ul3_mm2_per_chiplet")  * NUM_CHIPLETS,
#         "mac":              get("mac_mm2_per_chiplet")  * NUM_CHIPLETS,
#         "noc":              get("noc_mm2_per_chiplet")  * NUM_CHIPLETS,
#         "ctrl":             get("ctrl_mm2_per_chiplet") * NUM_CHIPLETS,
#         "nop_compute":      get("nop_mm2_per_chiplet")  * NUM_CHIPLETS,
#         "dram_phy_io":      get("dram_phy_mm2_io"),
#         "nop_io":           get("nop_mm2_io"),
#         "pcie_io":          get("pcie_mm2_io"),
#         "total":            get("total_system_mm2"),
#     }

#     results.append(r)

#     print(f"BW={bw:>3} GB/s : total area = {r['total']:.1f} mm²")
    
# ── Add Simba point ──────────────────────────────────────────────────────────
SIMBA_NOC_BW = 68
SIMBA_NOP_BW = 100
XCUT=6; YCUT=6;
NUM_CHIPLETS = XCUT * YCUT 
cmd = (
    f"{TECH} {MM} {NN} {XX} {YY} {SS} {BB} {RR} {FF} "
    f"{XCUT} {YCUT} {PKG} {IO} {SIMBA_NOC_BW} "
    f"{DDR} {DRAM_BW} {SIMBA_NOP_BW} {MAC_DIM} {UL3} 0"
)

out = subprocess.run(
    f"echo '{cmd}' | {BINARY}",
    shell=True,
    capture_output=True,
    text=True
).stdout

def get(key):
    for line in out.splitlines():
        if f"[AREA] {key}=" in line:
            return float(line.split("=")[1])
    return 0.0

simba_result = {
    "bw": "Simba",
    "l1":               get("l1_mm2_per_chiplet")   * NUM_CHIPLETS,
    "ul3":              get("ul3_mm2_per_chiplet")  * NUM_CHIPLETS,
    "mac":              get("mac_mm2_per_chiplet")  * NUM_CHIPLETS,
    "noc":              get("noc_mm2_per_chiplet")  * NUM_CHIPLETS,
    "ctrl":             get("ctrl_mm2_per_chiplet") * NUM_CHIPLETS,
    "nop_compute":      get("nop_mm2_per_chiplet")  * NUM_CHIPLETS,
    "dram_phy_io":      get("dram_phy_mm2_io"),
    "nop_io":           get("nop_mm2_io"),
    "pcie_io":          get("pcie_mm2_io"),
    "total":            get("total_system_mm2"),
}

results.append(simba_result)

print(
    f"Simba (NoC={SIMBA_NOC_BW}, NoP={SIMBA_NOP_BW}) "
    f": total area = {simba_result['total']:.1f} mm²"
)

# ── Collect data for Simba-4 ──────────────────────────────────────────────────────────────
XCUT=2; YCUT=2;
NUM_CHIPLETS = XCUT * YCUT 
cmd = (
    f"{TECH} {MM} {NN} {XX} {YY} {SS} {BB} {RR} {FF} "
    f"{XCUT} {YCUT} {PKG} {IO} {SIMBA_NOC_BW} "
    f"{DDR} {DRAM_BW} {SIMBA_NOP_BW} {MAC_DIM} {UL3} 0"
)

out = subprocess.run(
    f"echo '{cmd}' | {BINARY}",
    shell=True,
    capture_output=True,
    text=True
).stdout

def get(key):
    for line in out.splitlines():
        if f"[AREA] {key}=" in line:
            return float(line.split("=")[1])
    return 0.0

simba4_result = {
    "bw": "Simba-4",
    "l1":               get("l1_mm2_per_chiplet")   * NUM_CHIPLETS,
    "ul3":              get("ul3_mm2_per_chiplet")  * NUM_CHIPLETS,
    "mac":              get("mac_mm2_per_chiplet")  * NUM_CHIPLETS,
    "noc":              get("noc_mm2_per_chiplet")  * NUM_CHIPLETS,
    "ctrl":             get("ctrl_mm2_per_chiplet") * NUM_CHIPLETS,
    "nop_compute":      get("nop_mm2_per_chiplet")  * NUM_CHIPLETS,
    "dram_phy_io":      get("dram_phy_mm2_io"),
    "nop_io":           get("nop_mm2_io"),
    "pcie_io":          get("pcie_mm2_io"),
    "total":            get("total_system_mm2"),
}

results.append(simba4_result)

print(
    f"Simba-4 (NoC={SIMBA_NOC_BW}, NoP={SIMBA_NOP_BW}) "
    f": total area = {simba4_result['total']:.1f} mm²"
)

# ── Collect data for Simba-9 ──────────────────────────────────────────────────────────────
XCUT=3; YCUT=3;
NUM_CHIPLETS = XCUT * YCUT 
cmd = (
    f"{TECH} {MM} {NN} {XX} {YY} {SS} {BB} {RR} {FF} "
    f"{XCUT} {YCUT} {PKG} {IO} {SIMBA_NOC_BW} "
    f"{DDR} {DRAM_BW} {SIMBA_NOP_BW} {MAC_DIM} {UL3} 0"
)

out = subprocess.run(
    f"echo '{cmd}' | {BINARY}",
    shell=True,
    capture_output=True,
    text=True
).stdout

def get(key):
    for line in out.splitlines():
        if f"[AREA] {key}=" in line:
            return float(line.split("=")[1])
    return 0.0

simba9_result = {
    "bw": "Simba-9",
    "l1":               get("l1_mm2_per_chiplet")   * NUM_CHIPLETS,
    "ul3":              get("ul3_mm2_per_chiplet")  * NUM_CHIPLETS,
    "mac":              get("mac_mm2_per_chiplet")  * NUM_CHIPLETS,
    "noc":              get("noc_mm2_per_chiplet")  * NUM_CHIPLETS,
    "ctrl":             get("ctrl_mm2_per_chiplet") * NUM_CHIPLETS,
    "nop_compute":      get("nop_mm2_per_chiplet")  * NUM_CHIPLETS,
    "dram_phy_io":      get("dram_phy_mm2_io"),
    "nop_io":           get("nop_mm2_io"),
    "pcie_io":          get("pcie_mm2_io"),
    "total":            get("total_system_mm2"),
}

results.append(simba9_result)

print(
    f"Simba-9 (NoC={SIMBA_NOC_BW}, NoP={SIMBA_NOP_BW}) "
    f": total area = {simba9_result['total']:.1f} mm²"
)

# ── Plot configuration ───────────────────────────────────────────────────────
# x     = np.arange(len(BW_VALUES))
# xlabs = [f"{bw}" for bw in BW_VALUES]
x     = np.arange(len(results))
xlabs = [str(r["bw"]) for r in results]
width = 0.28

# ---------------------------------------------------------------------
# Stack order (bottom → top)
# ---------------------------------------------------------------------
COMP_KEYS = [
    "l1",
    "ul3",
    "mac",
    "ctrl",
    "noc",
    "nop_compute",
    "dram_phy_io",
    "pcie_io",
    "nop_io",
]

COMP_LABELS = [
    "L1 cache",
    "L2 cache",
    "Compute",
    "Control/DFT",
    "NoC",
    "NoP",
    "DRAM PHY",
    "PCIe",
    "NoP",
]

# ---------------------------------------------------------------------
# Publication-quality palette
# ---------------------------------------------------------------------
COMP_COLORS = [
    "#4C78A8",  # blue
    "#72B7B2",  # teal
    "#F58518",  # orange
    "#54A24B",  # green
    "#B279A2",  # purple
    "#E45756",  # red
    "#9D755D",  # brown
    "#BAB0AC",  # light gray
    "#79706E",  # dark gray
]

# IO die components → hatched
IO_KEYS = {
    "dram_phy_io",
    "pcie_io",
    "nop_io"
}

# ── Create Figure ────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(4, 3))

# bottoms = np.zeros(len(BW_VALUES))
bottoms = np.zeros(len(results))

# ── Stacked bars ─────────────────────────────────────────────────────────────
for key, label, color in zip(COMP_KEYS, COMP_LABELS, COMP_COLORS):

    heights = np.array([r[key] for r in results])

    is_io = key in IO_KEYS

    ax.bar(
        x,
        heights,
        width,
        bottom=bottoms,
        color=color,
        edgecolor="black",
        linewidth=1.3,
        hatch="///" if is_io else None,
    )

    bottoms += heights

# ── Total annotations ────────────────────────────────────────────────────────
for i, r in enumerate(results):
    stack_total = bottoms[i]
    ax.text(
        x[i],
        bottoms[i] + 0,
        f"{r['total']:.0f}",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold"
    )

# ── Axes formatting ──────────────────────────────────────────────────────────
ax.set_xticks(x)
ax.set_xticklabels(xlabs, fontsize=14)

# ax.set_xlabel(
#     "NoC = NoP Bandwidth (GB/s)",
#     fontsize=15,
#     fontweight="bold"
# )

ax.set_ylabel(
    "System Area (mm²)",
    fontsize=15,
    fontweight="bold"
)

# ax.set_title(
#     "512 TOPS System Area Breakdown vs NoC/NoP Bandwidth",
#     fontsize=15,
#     fontweight="bold",
# )

# ax.grid(
#     axis="y",
#     linestyle="--",
#     linewidth=0.7,
#     alpha=0.4
# )

ax.set_axisbelow(True)

ax.set_ylim(
    0,
    max(r["total"] for r in results) * 1.06
)

# Remove top/right spines for cleaner publication style
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# ── Grouped legends ──────────────────────────────────────────────────────────

# Compute die legend handles
compute_handles = [
    Patch(facecolor=c, edgecolor="black", label=l)
    for c, l in zip(
        COMP_COLORS[:6],
        COMP_LABELS[:6]
    )
]

# IO die legend handles (hatched)
io_handles = [
    Patch(
        facecolor=c,
        edgecolor="black",
        hatch="///",
        label=l
    )
    for c, l in zip(
        COMP_COLORS[6:],
        COMP_LABELS[6:]
    )
]

# # First legend → Compute Die
# leg1 = ax.legend(
#     handles=compute_handles,
#     title="Compute Die",
#     loc="best",
#     ncol=2,
#     frameon=True,
#     edgecolor="black",
#     fancybox=False,
#     fontsize=10,
#     title_fontsize=11,
#     columnspacing=1.2,
#     handlelength=1.6,
#     handletextpad=0.5,
#     borderpad=0.6,
#     labelspacing=0.5,
# )

# leg1.get_title().set_fontweight('bold')

# ax.add_artist(leg1)

# # Second legend → IO Die
# leg2 = ax.legend(
#     handles=io_handles,
#     title="I/O Die",
#     loc="best",
#     # bbox_to_anchor=(-0.22, -0.22),
#     ncol=len(io_handles)//2,
#     frameon=True,
#     edgecolor="black",
#     fancybox=False,
#     fontsize=9,
#     title_fontsize=10,
# )

# leg2.get_title().set_fontweight('bold')

# ── Single Combined Legend ───────────────────────────────────────────────────

combined_handles = [
    Patch(facecolor=COMP_COLORS[0], edgecolor="black", label="L1 cache"),
    Patch(facecolor=COMP_COLORS[1], edgecolor="black", label="L2 cache"),
    Patch(facecolor=COMP_COLORS[2], edgecolor="black", label="Compute"),
    Patch(facecolor=COMP_COLORS[3], edgecolor="black", label="Control/DFT"),
    Patch(facecolor=COMP_COLORS[4], edgecolor="black", label="NoC"),
    Patch(facecolor=COMP_COLORS[5], edgecolor="black", label="NoP"),

    Patch(
        facecolor=COMP_COLORS[6],
        edgecolor="black",
        hatch="///",
        label="DRAM PHY (I/O)"
    ),

    Patch(
        facecolor=COMP_COLORS[7],
        edgecolor="black",
        hatch="///",
        label="PCIe (I/O)"
    ),

    Patch(
        facecolor=COMP_COLORS[8],
        edgecolor="black",
        hatch="///",
        label="NoP (I/O)"
    ),
]
box = ax.get_position()

ax.set_position([
    box.x0,
    box.y0,
    box.width * 0.78,   # shrink width
    box.height
])
leg = ax.legend(
    handles=combined_handles,
    loc="best",
    # ncol=4,
    bbox_to_anchor=(1.04, 1.0),
    frameon=True,
    edgecolor="black",
    fancybox=False,
    fontsize=10,
    columnspacing=1.5,
    handlelength=1.6,
    handletextpad=0.6,
    borderpad=0.7,
    labelspacing=0.6,
)

# ── Layout / Save ────────────────────────────────────────────────────────────
fig.tight_layout()

out_pdf = "./results_apg/area_sweep_noc_nop.pdf"

plt.savefig(
    out_pdf,
    format="pdf",
    bbox_inches="tight"
)

print(f"\nSaved: {out_pdf}")

plt.show()