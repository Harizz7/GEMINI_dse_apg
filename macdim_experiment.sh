#!/bin/bash


# MANUAL CONFIGURATION: CHANGE NETWORK HERE
MODEL_NAME="vgg"  # Examples: "vgg", "resnet", "gpt_decode"

# Subfolder nesting inside macdim_experiment directory
BASE_DIR="macdim_experiment"
OUTPUT_DIR="${BASE_DIR}/macdim_experiment_${MODEL_NAME}"

mkdir -p "$OUTPUT_DIR"
mkdir -p "plots/macdim_experiment_plots_${MODEL_NAME}"

NN=1
BB=64
UL3=8192 # Locked at 8MB total buffer size

echo "Starting Target MAC Dimension Experimentation for ${MODEL_NAME^^}..."

# Loop over the two target TOPS configurations
for TOPS in 32 128; do
    # Loop over the 4 distinct tuple indices
    for TUPLE_IDX in 1 2 3 4; do
        
        # Assign variables based on the target TOPS and chosen tuple arrangement
        if [ "$TOPS" -eq 32 ]; then
            case $TUPLE_IDX in
                1) XX=4;  YY=4;  MAC_DIM=1024; XCUT=2; YCUT=2; SS=2 ;;
                2) XX=2;  YY=2;  MAC_DIM=4096; XCUT=1; YCUT=1; SS=1 ;;
                3) XX=8;  YY=4;  MAC_DIM=512;  XCUT=4; YCUT=2; SS=4 ;;
                4) XX=4;  YY=2;  MAC_DIM=2048; XCUT=2; YCUT=1; SS=2 ;;
            esac
        elif [ "$TOPS" -eq 128 ]; then
            case $TUPLE_IDX in
                1) XX=8;  YY=8;  MAC_DIM=1024; XCUT=4; YCUT=4; SS=4 ;;
                2) XX=4;  YY=4;  MAC_DIM=4096; XCUT=2; YCUT=2; SS=2 ;;
                3) XX=16; YY=8; MAC_DIM=512;  XCUT=8; YCUT=4; SS=8 ;;
                4) XX=8;  YY=4;  MAC_DIM=2048; XCUT=4; YCUT=2; SS=4 ;;
            esac
        fi

        # Loop over the target Bandwidths
        for BW in 32 128; do
            
            CSV_FILE="${OUTPUT_DIR}/data_TOPS${TOPS}_TUPLE${TUPLE_IDX}_BW${BW}.csv"
            rm -f "$CSV_FILE"
            
            echo "Generating: TOPS=${TOPS} (Tuple ${TUPLE_IDX}: ${XX}x${YY} Array, MAC=${MAC_DIM}), BW=${BW} -> ${CSV_FILE}"
            
            # Format: tech mm nn xx yy ss bb rr ff xcut ycut pkg IO NoP_bw DDR DRAM_bw NoC_bw mac_dim ul3 total_tops
            ECHO_STR="12 0 $NN $XX $YY $SS $BB 100 1 $XCUT $YCUT SI UCIe $BW GDDR6X $BW $BW $MAC_DIM $UL3 0"
            
            # Stacking loop to leverage seed-and-jitter diversity
            for i in {1..5}; do
                echo "$ECHO_STR" | ./build/stschedule | grep "^ML_DATA" >> "$CSV_FILE"
            done
        done
    done
done

echo "Data Generation Complete! Files saved in ./${OUTPUT_DIR}/"