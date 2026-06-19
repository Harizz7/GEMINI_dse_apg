import os
import matplotlib
matplotlib.use('Agg') # Headless execution mode
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# MANUAL CONFIGURATION: CHANGE NETWORK HERE
MODEL_NAME = "vgg"  # Examples: "resnet", "gpt_decode", "llama2_7b_decode_2048"

column_names = ['Row_Type', 'Segment_ID', 'Is_Valid', 'Energy', 'Time', 'Placements', 'Partitions']
num_samples = 400000

data_dir = f"macdim_experiment/macdim_experiment_{MODEL_NAME}"
plot_dir = f"plots/macdim_experiment_plots_{MODEL_NAME}"
os.makedirs(plot_dir, exist_ok=True)

# Tuple metadata definitions to match your code-compliant hardware modifications
macdim_desc = {
    32: {1: "4x4 Array, MAC=1024", 2: "2x2 Array, MAC=4096", 3: "8x4 Array, MAC=512",  4: "4x2 Array, MAC=2048"},
    128: {1: "8x8 Array, MAC=1024", 2: "4x4 Array, MAC=4096", 3: "16x8 Array, MAC=512", 4: "8x4 Array, MAC=2048"}
}

# Dictionary setup to dynamically bundle the 4 specific TOPS + BW target buckets
grouped_combinations = {
    "TOPS32_BW32":   {"energies": [], "times": []},
    "TOPS32_BW128":  {"energies": [], "times": []},
    "TOPS128_BW32":  {"energies": [], "times": []},
    "TOPS128_BW128": {"energies": [], "times": []}
}

# PROCESS DATA AND PRINT LOG TABLE
print(f"\nAnalyzing '{data_dir}' for Network: {MODEL_NAME.upper()}")
print(f"{'TOPS':<6} | {'Tuple CONFIG':<22} | {'BW':<5} | {'ENERGY MEAN (pJ)':<16} | {'ENERGY RANGE (pJ)':<22} | {'LATENCY MEAN (Cyc)':<18} | {'LATENCY RANGE (Cyc)'}")
print("-" * 120)

for tops in [32, 128]:
    for tuple_idx in [1, 2, 3, 4]:
        for bw in [32, 128]:
            
            file_path = f"{data_dir}/data_TOPS{tops}_TUPLE{tuple_idx}_BW{bw}.csv"
            config_str = macdim_desc[tops][tuple_idx]
            group_key = f"TOPS{tops}_BW{bw}"
            
            if not os.path.exists(file_path):
                continue
                
            try:
                df = pd.read_csv(file_path, header=None, names=column_names)
            except pd.errors.EmptyDataError:
                continue
                
            df_valid = df[df['Is_Valid'] == 1].copy()
            if df_valid.empty:
                print(f"{tops:<6} | {config_str:<22} | {bw:<5} | [!] No valid architectural mappings found.")
                continue
                
            num_segments = int(df_valid['Segment_ID'].max()) + 1
            
            total_energies = np.zeros(num_samples)
            total_times = np.zeros(num_samples)
            
            # Combine across segments via unique sampling draws
            for seg_id in range(num_segments):
                seg_data = df_valid[df_valid['Segment_ID'] == seg_id]
                if len(seg_data) == 0:
                    continue
                seg_energies = seg_data['Energy'].values
                seg_times = seg_data['Time'].values
                
                random_indices = np.random.randint(0, len(seg_data), size=num_samples)
                total_energies += seg_energies[random_indices]
                total_times += seg_times[random_indices]
            
            # Pack data points directly into their shared target grouping
            grouped_combinations[group_key]["energies"].extend(total_energies)
            grouped_combinations[group_key]["times"].extend(total_times)
            
            # Metrics Calculation for the row logger
            mean_e = np.mean(total_energies)
            min_e, max_e = np.min(total_energies), np.max(total_energies)
            range_e_str = f"{min_e:.2e} - {max_e:.2e}"
            
            mean_t = np.mean(total_times)
            min_t, max_t = np.min(total_times), np.max(total_times)
            range_t_str = f"{int(min_t)} - {int(max_t)}"
            
            print(f"{tops:<6} | {config_str:<22} | {bw:<5} | {mean_e:<16.2e} | {range_e_str:<22} | {mean_t:<18.2e} | {range_t_str}")

# GENERATE THE 4 INTEGRATED PLOTS & OUTPUT BLOCK SUMMARIES
for group_key, target_arrays in grouped_combinations.items():
    raw_energies = target_arrays["energies"]
    raw_times = target_arrays["times"]
    
    if len(raw_energies) == 0:
        continue
        
    master_energies = np.array(raw_energies)
    master_times = np.array(raw_times)
    
    # Calculate unified block metrics
    mean_energy = np.mean(master_energies)
    min_energy, max_energy = np.min(master_energies), np.max(master_energies)
    
    mean_latency = np.mean(master_times)
    min_latency, max_latency = np.min(master_times), np.max(master_times)
    
    # Format labels split clean
    parts = group_key.split("_")
    tops_val = parts[0].replace("TOPS", "")
    bw_val = parts[1].replace("BW", "")
    
    # Log unified combination blockout summaries to the terminal window
    print("\n" + "="*65)
    print(f"COMBINED METRICS FOR STRATUM: {tops_val} TOPS @ {bw_val} GB/s Bandwidth")
    print("="*65)
    print(f"ENERGY MEAN   : {mean_energy:.4e} pJ")
    print(f"ENERGY RANGE  : {min_energy:.4e} to {max_energy:.4e} pJ")
    print("-"*65)
    print(f"LATENCY MEAN  : {mean_latency:.4e} Cycles")
    print(f"LATENCY RANGE : {int(min_latency)} to {int(max_latency)} Cycles")
    print("="*65 + "\n")
    
    # Generate unified plot figures
    sns.set_theme(style="darkgrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(f"Combined Distribution ({MODEL_NAME}) — {tops_val} TOPS, BW: {bw_val} GB/s\n(Aggregated Across Core Array Variants)", fontsize=13, fontweight='bold')
    
    # Combined Energy Distribution
    sns.histplot(master_energies, bins=60, ax=ax1, color='teal', kde=True)
    ax1.set_title(f"Unified Energy Profile\nMean: {mean_energy:.3e} pJ")
    ax1.set_xlabel('Energy (pJ)')
    ax1.set_ylabel('Frequency')
    
    # Combined Latency Distribution
    sns.histplot(master_times, bins=60, ax=ax2, color='crimson', kde=True)
    ax2.set_title(f"Unified Latency Profile\nMean: {mean_latency:.3e} Cycles")
    ax2.set_xlabel('Time (Clock Cycles)')
    ax2.set_ylabel('Frequency')
    
    plt.tight_layout()
    plot_filename = f"combined_dist_{group_key}_{MODEL_NAME}.png"
    plot_path = os.path.join(plot_dir, plot_filename)
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved aggregated combination plot to: {plot_path}")

print("\nProcessing complete! 4 unified configuration plots saved successfully.")