#!/bin/bash
# Sweep: model x ubuf_size for DECODE at seq_len=2048 (KV cache length)
# H=1 (single new token), decode_len=2048
# batch sizes: 16, 32, 64, 128
# ubuf sizes:  256, 512, 1024, 2048 KB
# Fixed config: 12nm, PolarCore, 4-chiplet (2x2), 6x6 cores, mac_dim=1024
# NoC=16 GB/s, NoP=16 GB/s, DRAM=144 GB/s, SI package, USR IO
#
# Models (all decode at seq_len=2048):
#   Llama-2 7B  : nn=23, n_layers=32
#   Llama-2 13B : nn=31, n_layers=40
#   Llama-3.2 3B: nn=40, n_layers=28
#   Llama-3 8B  : nn=48, n_layers=32
#
# Output: ./results_apg/results_decode.csv

BINARY=./build/stschedule
OUTDIR=./results_apg_decode
mkdir -p $OUTDIR

# echo "model,n_layers,seq_len,batch,ubuf_kb,total_energy_pJ,total_latency_cycles,mac_pJ,buf_pJ,ubuf_pJ,noc_pJ,nop_pJ,dram_pJ" > $OUTFILE

# declare -a MODELS=("llama2_7b:23:32" "llama2_13b:31:40" "llama3_3b:40:28" "llama3_8b:48:32")
declare -a MODELS=("llama2_7b:23:32" "opt_6p7b:62:32" "llama3_3b:40:28" "llama3_8b:48:32")
SEQ_LEN=2048

BATCH_SIZES=(16 32 64 128)
UBUF_SIZES=(128 256 512 1024 2048 4096)

TECH=12; MM=0; FF=1; PKG=SI; IO=UCIe; DDR=GDDR6X; MAC_DIM=1024
XX=6; YY=6; SS=1; XCUT=3; YCUT=3; NOP_BW=100; NOC_BW=68; DRAM_BW=72; RR=200

TMPFILE=$(mktemp)

for MODEL_ENTRY in "${MODELS[@]}"; do
    MODEL_NAME=$(echo $MODEL_ENTRY | cut -d: -f1)
    NN=$(echo $MODEL_ENTRY | cut -d: -f2)
    N_LAYERS=$(echo $MODEL_ENTRY | cut -d: -f3)

    # Per-model energy/latency CSV
    MODEL_CSV=$OUTDIR/${MODEL_NAME}_results.csv
    echo "system_tops,model,n_layers,seq_len,batch,ubuf_kb,total_energy_pJ,total_latency_cycles,mac_pJ,buf_pJ,ubuf_pJ,noc_pJ,nop_pJ,dram_pJ" > $MODEL_CSV

    # Per-model lifetime subdirectory
    LIFETIME_DIR=$OUTDIR/${MODEL_NAME}_lifetimes
    mkdir -p $LIFETIME_DIR

    for BB in "${BATCH_SIZES[@]}"; do
        for UL3 in "${UBUF_SIZES[@]}"; do
            echo "Running model=$MODEL_NAME batch=$BB ubuf=${UL3}KB ..."

            # Write output to temp file instead of capturing in variable
            # (avoids bash command-substitution buffer overflow for large LLM outputs)
            echo "$TECH $MM $NN $XX $YY $SS $BB $RR $FF $XCUT $YCUT $PKG $IO $NOP_BW $DDR $DRAM_BW $NOC_BW $MAC_DIM $UL3 0" \
                | $BINARY > "$TMPFILE" 2>/dev/null

            # Save lifetime log
            if [ -f lifetime_log.csv ]; then
                mv lifetime_log.csv $LIFETIME_DIR/lifetime_b${BB}_ul3${UL3}.csv
            fi

            TOTAL_E=$(grep "Total Energy"  "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
            TOTAL_T=$(grep "Total Latency" "$TMPFILE" | grep -oE '[0-9]+'              | head -1)
            MAC_E=$(  grep "^  MAC"        "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
            BUF_E=$(  grep "^  Buffer"     "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
            UBUF_E=$( grep "^  Ubuf"       "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
            NOC_E=$(  grep "^  NoC"        "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
            NOP_E=$(  grep "^  NoP"        "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)
            DRAM_E=$( grep "^  DRAM"       "$TMPFILE" | grep -oE '[0-9]+\.[0-9e+\-]+' | head -1)

            if [ -z "$TOTAL_E" ]; then
                echo "  -> FAILED"
                echo "128,$MODEL_NAME,$N_LAYERS,$SEQ_LEN,$BB,$UL3,FAILED,FAILED,FAILED,FAILED,FAILED,FAILED,FAILED,FAILED" >> $MODEL_CSV
            else
                echo "  -> E=$TOTAL_E pJ, T=$TOTAL_T cycles"
                echo "128,$MODEL_NAME,$N_LAYERS,$SEQ_LEN,$BB,$UL3,$TOTAL_E,$TOTAL_T,$MAC_E,$BUF_E,$UBUF_E,$NOC_E,$NOP_E,$DRAM_E" >> $MODEL_CSV
            fi
        done
    done

    echo "Model $MODEL_NAME done. Results: $MODEL_CSV, Lifetimes: $LIFETIME_DIR/"
    echo ""
done

rm -f "$TMPFILE"
echo "Done."