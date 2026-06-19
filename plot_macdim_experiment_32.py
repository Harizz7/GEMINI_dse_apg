import os
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# MANUAL CONFIGURATION: CHANGE NETWORK HERE
MODEL_NAME = "resnet"
TOPS = 32
BW_LIST = [32, 128]
TUPLES = [1, 2, 3, 4]
num_samples = 400000

column_names = ['Row_Type', 'Segment_ID', 'Is_Valid', 'Energy', 'Time', 'Placements', 'Partitions']

# Directory layout
data_dir = f"macdim_experiment_32/macdim_experiment_32_{MODEL_NAME}"
plot_dir = f"plots/macdim_experiment_32_plots_{MODEL_NAME}"
os.makedirs(plot_dir, exist_ok=True)

colors = {32: 'teal', 128: 'crimson'}

print(f"Generating 2 isolated aggregate plots for {MODEL_NAME}...\n")

for BW in BW_LIST:
    aggregated_energies = []
    aggregated_times = []

    # Sum across all tuples for the current BW
    for TUPLE_IDX in TUPLES:
        file_path = f"{data_dir}/data_TOPS{TOPS}_TUPLE{TUPLE_IDX}_BW{BW}.csv"

        if not os.path.exists(file_path):
            continue

        try:
            df = pd.read_csv(file_path, header=None, names=column_names)
        except pd.errors.EmptyDataError:
            continue

        df_valid = df[df['Is_Valid'] == 1].copy()
        if df_valid.empty:
            continue

        num_segments = int(df_valid['Segment_ID'].max()) + 1
        total_energies = np.zeros(num_samples)
        total_times = np.zeros(num_samples)

        # Segment convolution
        for seg_id in range(num_segments):
            seg_data = df_valid[df_valid['Segment_ID'] == seg_id]
            if len(seg_data) == 0:
                continue
            indices = np.random.randint(0, len(seg_data), size=num_samples)
            total_energies += seg_data['Energy'].values[indices]
            total_times    += seg_data['Time'].values[indices]

        aggregated_energies.extend(total_energies)
        aggregated_times.extend(total_times)

    # Generate the single plot for this BW if data exists
    if len(aggregated_energies) > 0:
        arr_e = np.array(aggregated_energies)
        arr_t = np.array(aggregated_times)
        
        mean_e = np.mean(arr_e)
        mean_t = np.mean(arr_t)
        
        print(f"BW={BW} GB/s | Mean Energy: {mean_e:.3e} pJ | Mean Latency: {mean_t:.3e} Cycles")

        sns.set_theme(style="darkgrid")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f"Combined Distribution ({MODEL_NAME}) — {TOPS} TOPS, BW: {BW} GB/s\n(Aggregated Across Core Array Variants)", fontsize=14, fontweight='bold')

        # Energy Histogram
        sns.histplot(arr_e, bins=60, ax=ax1, color=colors[BW], kde=True)
        ax1.set_title(f"Unified Energy Profile\nMean: {mean_e:.3e} pJ")
        ax1.set_xlabel("Energy (pJ)")
        ax1.set_ylabel('Frequency')

        # Latency Histogram
        sns.histplot(arr_t, bins=60, ax=ax2, color=colors[BW], kde=True)
        ax2.set_title(f"Unified Latency Profile\nMean: {mean_t:.3e} Cycles")
        ax2.set_xlabel("Time (Clock Cycles)")
        ax2.set_ylabel('Frequency')

        plt.tight_layout()
        hist_path = os.path.join(plot_dir, f"combined_dist_TOPS{TOPS}_BW{BW}_{MODEL_NAME}.png")
        plt.savefig(hist_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        print(f" -> Saved: {hist_path}")
    else:
        print(f"BW={BW} GB/s | [!] No valid data found to plot.")

print("\nDone. Exactly two aggregate plots generated.")