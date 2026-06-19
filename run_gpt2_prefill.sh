#!/bin/bash
# =============================================================
# GEMINI Run Script — GPT2-XL Prefill, 4-chiplet 72 TOPS
# =============================================================
# Hardware Configuration:
#   Process node   : 12nm
#   Total compute  : 72 TOPS
#   Core microarch : PolarCore (mm=0)
#   Network        : GPT2-XL prefill block (nn=16)
#   Core mesh      : 6x6 = 36 cores total
#   MAC dim/core   : 1024
#   Chiplets       : 2x2 = 4 chiplets, each 3x3 cores
#   Package        : Silicon Interposer (SI)
#   D2D interface  : USR
#   NoP bandwidth  : 16 GB/s
#   DRAM type      : GDDR6X
#   DRAM bandwidth : 144 GB/s
#   NoC bandwidth  : 16 GB/s
#   Shared buffer  : 1024 KB per core
#   Batch size     : 32
#   SA rounds      : 50
#   Cost function  : energy x latency (ff=1)
# =============================================================

BINARY=./build/stschedule

if [ ! -f "$BINARY" ]; then
    echo "ERROR: Binary $BINARY not found. Run 'make' first."
    exit 1
fi

echo "12 0 16 6 6 3 128 50 1 2 2 SI USR 16 GDDR6X 144 16 1024 1024 0" | $BINARY

# echo "<tech> <mm> <nn> <xx> <yy> <ss> <bb> <rr> <ff> <xcut> <ycut> <pkg> <IO> <NoP_bw> <DDR> <DRAM_bw> <NoC_bw> <mac_dim> <ul3> <total_tops>"
# tech    : process node (nm)
# mm      : microarch (0=PolarCore, 1=Eyeriss)
# nn      : network ID (16=GPT2 prefill)
# xx      : cores in X dimension
# yy      : cores in Y dimension
# ss      : stride
# bb      : batch size
# rr      : SA rounds
# ff      : cost function (1=ExT, 2=T only, 3=E only)
# xcut    : chiplets in X
# ycut    : chiplets in Y
# pkg     : package type (OS/FO/SI)
# IO      : D2D interface (USR/XSR/UCIe)
# NoP_bw  : NoP bandwidth (GB/s)
# DDR     : DRAM type (GDDR6X/HBM)
# DRAM_bw : DRAM bandwidth (GB/s)
# NoC_bw  : NoC bandwidth (GB/s)
# mac_dim : MAC array dimension per core
# ul3     : shared buffer size (KB)
# total_tops : unused, set 0