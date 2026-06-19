#!/bin/bash

# Create the directories for the CSVs and the plots
mkdir -p random_exp_12
mkdir -p plots/random_exp_12_plots

NN=2
BB=64
MAC_DIM=1024

echo "Starting Massive 12-case GEMINI Data Generation (10x Multiplier)..."

for TOPS in 8 32 128 512; do
    for BW in 32 64 128; do
        
        # Calculate hardware parameters based on TOPS
        case $TOPS in
            8)   XX=2;  YY=2;  XCUT=1; YCUT=1; UL3=2048; SS=1 ;;
            32)  XX=4;  YY=4;  XCUT=2; YCUT=2; UL3=512;  SS=2 ;;
            128) XX=8;  YY=8;  XCUT=4; YCUT=4; UL3=128;  SS=4 ;;
            512) XX=16; YY=16; XCUT=8; YCUT=8; UL3=32;   SS=8 ;;
        esac

        CSV_FILE="random_exp_12/data_TOPS${TOPS}_BW${BW}.csv"
        
        # IMPORTANT: Delete the old file if it exists so we start fresh!
        rm -f "$CSV_FILE"
        
        echo "Generating: TOPS=${TOPS}, BW=${BW} (Stacking 10 runs...) -> ${CSV_FILE}"
        
        ECHO_STR="12 0 $NN $XX $YY $SS $BB 100 1 $XCUT $YCUT SI UCIe $BW GDDR6X $BW $BW $MAC_DIM $UL3 0"
        
        # The Stacking Loop: Run the framework 10 times and APPEND (>>) the data
        for i in {1..10}; do
            echo "$ECHO_STR" | ./build/stschedule | grep "^ML_DATA" >> "$CSV_FILE"
        done
        
    done
done

echo "All 12 massive datasets generated successfully in ./random_exp_12/"