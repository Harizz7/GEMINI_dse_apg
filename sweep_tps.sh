#!/bin/bash
# Sweep: prefill at seq_len=2048
# Fixed ubuf, vary batch size only
BINARY=./build/stschedule
OUTDIR=./results_apg_tps
mkdir -p $OUTDIR

declare -a MODELS=("llama2_7b:19:32" "opt_6p7b:58:32" "llama3_3b:36:28" "llama3_8b:44:32")

BATCH_SIZES=(1 2 4 8 16 32 64 128)
UL3=16384   # fixed ubuf KB
SEQ_LEN=512

# Fixed system config
TECH=12; MM=0; FF=1; PKG=SI; IO=UCIe; DDR=GDDR6X; MAC_DIM=1024
XX=4; YY=4; SS=1; XCUT=2; YCUT=2; NOP_BW=100; NOC_BW=68; DRAM_BW=32; RR=50

TMPFILE=$(mktemp)

for MODEL_ENTRY in "${MODELS[@]}"; do
    MODEL_NAME=$(echo $MODEL_ENTRY | cut -d: -f1)
    NN=$(echo $MODEL_ENTRY | cut -d: -f2)
    N_LAYERS=$(echo $MODEL_ENTRY | cut -d: -f3)

    MODEL_CSV=$OUTDIR/${MODEL_NAME}_batch_sweep.csv
    echo "system_tops,model,n_layers,seq_len,batch,ubuf_kb,total_energy_pJ,total_latency_cycles,mac_pJ,buf_pJ,ubuf_pJ,noc_pJ,nop_pJ,dram_pJ,compute_util,ubuf_util,dram_bw_util" > $MODEL_CSV

    for BB in "${BATCH_SIZES[@]}"; do
        echo "Running model=$MODEL_NAME batch=$BB ubuf=${UL3}KB ..."

        echo "$TECH $MM $NN $XX $YY $SS $BB $RR $FF $XCUT $YCUT $PKG $IO $NOP_BW $DDR $DRAM_BW $NOC_BW $MAC_DIM $UL3 0" \
            | $BINARY > "$TMPFILE" 2>/dev/null

        TOTAL_E=$(grep "Total Energy"  "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
        TOTAL_T=$(grep "Total Latency" "$TMPFILE" | grep -oE '[0-9]+'              | head -1)
        MAC_E=$(  grep "^  MAC"        "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
        BUF_E=$(  grep "^  Buffer"     "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
        UBUF_E=$( grep "^  Ubuf"       "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
        NOC_E=$(  grep "^  NoC"        "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
        NOP_E=$(  grep "^  NoP"        "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
        DRAM_E=$( grep "^  DRAM"       "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
        COMP_UTIL=$(grep "^\[UTIL\]" "$TMPFILE" | grep -oP 'system_compute=\K[0-9.]+')
        UBUF_UTIL=$(grep "^\[UTIL\]" "$TMPFILE" | grep -oP 'avg_ubuf=\K[0-9.]+')
        DRAM_UTIL=$(grep "^\[UTIL\]" "$TMPFILE" | grep -oP 'dram_bw=\K[0-9.]+')

        if [ -z "$TOTAL_E" ]; then
            echo "  -> FAILED"
            echo "72,$MODEL_NAME,$N_LAYERS,$SEQ_LEN,$BB,$UL3,FAILED,FAILED,FAILED,FAILED,FAILED,FAILED,FAILED,FAILED,FAILED,FAILED,FAILED" >> $MODEL_CSV
        else
            echo "  -> E=$TOTAL_E pJ, T=$TOTAL_T cycles"
            echo "72,$MODEL_NAME,$N_LAYERS,$SEQ_LEN,$BB,$UL3,$TOTAL_E,$TOTAL_T,$MAC_E,$BUF_E,$UBUF_E,$NOC_E,$NOP_E,$DRAM_E,$COMP_UTIL,$UBUF_UTIL,$DRAM_UTIL" >> $MODEL_CSV
        fi
    done

    echo "Model $MODEL_NAME done. Results: $MODEL_CSV"
    echo ""
done

rm -f "$TMPFILE"
echo "All done. Results in $OUTDIR"