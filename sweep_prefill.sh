#!/bin/bash
# Sweep: prefill at seq_len=2048
BINARY=./build/stschedule
OUTDIR=./results_apg
mkdir -p $OUTDIR

declare -a MODELS=("llama2_7b:19:32" "opt_6p7b:58:32" "llama3_3b:36:28" "llama3_8b:44:32")
BATCH_SIZES=(16)
UBUF_SIZES=(512 )
SEQ_LEN=2048

TECH=12; MM=0; FF=1; PKG=SI; IO=UCIe; DDR=GDDR6X; MAC_DIM=1024
XX=6; YY=6; SS=1; XCUT=6; YCUT=6; NOP_BW=100; NOC_BW=68; DRAM_BW=72; RR=50

TMPFILE=$(mktemp)

for MODEL_ENTRY in "${MODELS[@]}"; do
    MODEL_NAME=$(echo $MODEL_ENTRY | cut -d: -f1)
    NN=$(echo $MODEL_ENTRY | cut -d: -f2)
    N_LAYERS=$(echo $MODEL_ENTRY | cut -d: -f3)

    # Main results CSV
    MODEL_CSV=$OUTDIR/${MODEL_NAME}_results.csv
    echo "system_tops,model,n_layers,seq_len,batch,ubuf_kb,total_energy_pJ,total_latency_cycles,mac_pJ,buf_pJ,ubuf_pJ,noc_pJ,nop_pJ,dram_pJ,compute_util,ubuf_util,dram_bw_util" > $MODEL_CSV

    # BW distribution CSV — one row per (batch, ubuf, layer_tile)
    BW_CSV=$OUTDIR/${MODEL_NAME}_bw_dist.csv
    echo "batch,ubuf_kb,layer_id,al1_bw_GBs,wl1_bw_GBs,ol1_bw_GBs,ol2_bw_GBs,ul3_bw_GBs" > $BW_CSV

    LIFETIME_DIR=$OUTDIR/${MODEL_NAME}_lifetimes
    mkdir -p $LIFETIME_DIR

    for BB in "${BATCH_SIZES[@]}"; do
        for UL3 in "${UBUF_SIZES[@]}"; do
            echo "Running model=$MODEL_NAME batch=$BB ubuf=${UL3}KB ..."

            echo "$TECH $MM $NN $XX $YY $SS $BB $RR $FF $XCUT $YCUT $PKG $IO $NOP_BW $DDR $DRAM_BW $NOC_BW $MAC_DIM $UL3 0" \
                | $BINARY > "$TMPFILE" 2>/dev/null

            if [ -f lifetime_log.csv ]; then
                mv lifetime_log.csv $LIFETIME_DIR/lifetime_b${BB}_ul3${UL3}.csv
            fi

            # Append per-tile BW distribution (bw_distribution.csv written by binary)
            if [ -f bw_distribution.csv ]; then
                tail -n +2 bw_distribution.csv | awk -v bb=$BB -v ul3=$UL3 -F',' \
                    '{print bb","ul3","$0}' >> $BW_CSV
                rm -f bw_distribution.csv
            fi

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
    done

    echo "Model $MODEL_NAME done. Results: $MODEL_CSV, BW dist: $BW_CSV"
    echo ""
done

rm -f "$TMPFILE"
echo "All done. Results in $OUTDIR"