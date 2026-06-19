#!/bin/bash

# MANUAL CONFIGURATION: CHANGE NETWORK HERE
MODEL_NAME="resnet"  # Examples: "vgg", "resnet", "gpt_decode"

# Subfolder nesting inside macdim_experiment directory
BASE_DIR="macdim_experiment_32"
OUTPUT_DIR="${BASE_DIR}/macdim_experiment_32_${MODEL_NAME}"

mkdir -p "$OUTPUT_DIR"
mkdir -p "plots/macdim_experiment_32_plots_${MODEL_NAME}"

NN=2
BB=64
UL3=8192 # Locked at 8MB total buffer size
TOPS=32  # Locked at 32 TOPS for this specific experiment

echo "Starting Corrected 32 TOPS MAC Dimension Sweep for ${MODEL_NAME^^}..."
echo "------------------------------------------------------------"

# Loop through ALL 4 distinct tuple layout variants
for TUPLE_IDX in 1 2 3 4; do
    
    # Assign correct spatial unrolling parameters for 32 TOPS target layout
    case $TUPLE_IDX in
        1) XX=4;  YY=4;  MAC_DIM=1024; XCUT=2; YCUT=2; SS=2 ;;
        2) XX=2;  YY=2;  MAC_DIM=4096; XCUT=1; YCUT=1; SS=1 ;;
        3) XX=8;  YY=4;  MAC_DIM=512;  XCUT=4; YCUT=2; SS=4 ;;
        4) XX=4;  YY=2;  MAC_DIM=2048; XCUT=2; YCUT=1; SS=2 ;;
    esac

    # Loop over your two target bandwidth configurations (Now yielding a true 4x timing delta!)
    for BW in 32 128; do
        
        CSV_FILE="${OUTPUT_DIR}/data_TOPS${TOPS}_TUPLE${TUPLE_IDX}_BW${BW}.csv"
        rm -f "$CSV_FILE"
        
        echo "Simulating: Tuple ${TUPLE_IDX} (${XX}x${YY}, MAC=${MAC_DIM}) @ BW=${BW} GB/s -> ${CSV_FILE}"
        
        ECHO_STR="12 0 $NN $XX $YY $SS $BB 100 1 $XCUT $YCUT SI UCIe $BW GDDR6X $BW $BW $MAC_DIM $UL3 0"
        
        # Accumulate seed-and-jitter search results
        for i in {1..5}; do
            echo "$ECHO_STR" | ./build/stschedule | grep "^ML_DATA" >> "$CSV_FILE"
        done
    done
done

echo "------------------------------------------------------------"
echo "Data Generation Complete! Corrected files saved in ./${OUTPUT_DIR}/"