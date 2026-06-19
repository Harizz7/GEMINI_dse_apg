#!/bin/bash
# =============================================================
# GEMINI Run Script
# Usage: ./run_gemini.sh
# Tune parameters in the CONFIGURATION section below.
# =============================================================
# INPUT FORMAT (from main.cpp):
# <tech> <mm> <nn> <xx> <yy> <ss> <bb> <rr> <ff> <xcut> <ycut>
# <pkg> <IO> <NoP_bw> <DDR> <DRAM_bw> <NoC_bw> <mac_dim> <ul3> <total_tops>
#
# tech     : process node (nm). Options: 7, 12
# mm       : microarch. 0=PolarCore, 1=Eyeriss
# nn       : network ID.  16=GPT2 prefill block, 17=GPT2 decode block
# xx       : cores in X dimension (total cores = xx * yy)
# yy       : cores in Y dimension
# ss       : stride (typically xx/2)
# bb       : batch size
# rr       : SA rounds for spatial placement search
# ff       : cost function. 1=ExT, 2=T only, 3=E only
# xcut     : chiplets in X (total chiplets = xcut * ycut)
# ycut     : chiplets in Y
# pkg      : package type. OS=organic substrate, FO=fan-out, SI=silicon interposer
# IO       : D2D interface. USR=ultra-short-reach, XSR=extra-short-reach, UCIe
# NoP_bw   : NoP bandwidth (GB/s)
# DDR      : DRAM type. GDDR6X or HBM
# DRAM_bw  : DRAM bandwidth (GB/s)
# NoC_bw   : on-chip NoC bandwidth (GB/s)
# mac_dim  : MAC array dimension per core. Options: 512,1024,2048,4096,8192
# ul3      : shared on-chip buffer per core (KB)
# total_tops: unused, set 0
# =============================================================

BINARY=./build/stschedule

# ---- CONFIGURATION ----
TECH=12         # process node (nm)
MM=0            # microarch (0=PolarCore)
NN=16           # network (16=GPT2 prefill, 17=GPT2 decode)
XX=6            # cores in X
YY=6            # cores in Y
SS=3            # stride (xx/2)
BB=128           # batch size
RR=50           # SA rounds
FF=1            # cost function (1=ExT)
XCUT=2          # chiplets in X
YCUT=2          # chiplets in Y
PKG=SI          # package (OS/FO/SI)
IO=USR          # D2D IO (USR/XSR/UCIe)
NOP_BW=128       # NoP bandwidth (GB/s)
DDR=GDDR6X      # DRAM type (GDDR6X/HBM)
DRAM_BW=144     # DRAM bandwidth (GB/s)
NOC_BW=16       # NoC bandwidth (GB/s)
MAC_DIM=1024    # MAC array dim (512/1024/2048/4096/8192)
UL3=1024        # on-chip buffer per core (KB)
TOTAL_TOPS=0    # unused
# -----------------------

if [ ! -f "$BINARY" ]; then
    echo "ERROR: $BINARY not found. Run 'make' first."
    exit 1
fi

echo "========================================"
echo " GEMINI Run"
echo " Network : nn=$NN (16=prefill,17=decode)"
echo " Chiplets: ${XCUT}x${YCUT}=$(( XCUT*YCUT )) chiplets"
echo " Cores   : ${XX}x${YY}=$(( XX*YY )) total, $(( XX*YY / XCUT / YCUT )) per chiplet"
echo " MAC dim : $MAC_DIM"
echo " UL3     : ${UL3} KB"
echo " Batch   : $BB"
echo " DRAM BW : ${DRAM_BW} GB/s ($DDR)"
echo " NoC BW  : ${NOC_BW} GB/s"
echo " NoP BW  : ${NOP_BW} GB/s ($IO on $PKG)"
echo "========================================"

echo "$TECH $MM $NN $XX $YY $SS $BB $RR $FF $XCUT $YCUT $PKG $IO $NOP_BW $DDR $DRAM_BW $NOC_BW $MAC_DIM $UL3 $TOTAL_TOPS" \
    | $BINARY