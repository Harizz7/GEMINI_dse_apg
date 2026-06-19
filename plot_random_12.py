import os
import matplotlib
matplotlib.use('Agg') # Headless mode
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

column_names = ['Row_Type', 'Segment_ID', 'Is_Valid', 'Energy', 'Time', 'Placements', 'Partitions']
num_samples = 40000

tops_list = [8, 32, 128, 512]
bw_list = [32, 64, 128]

plot_dir = "plots/random_exp_12_plots"
os.makedirs(plot_dir, exist_ok=True)

for tops in tops_list:
    for bw in bw_list:
        file_path = f"random_exp_12/data_TOPS{tops}_BW{bw}.csv"
        plot_path = os.path.join(plot_dir, f"hist_TOPS{tops}_BW{bw}.png")
        
        print(f"\nProcessing TOPS={tops}, BW={bw}...")
        
        if not os.path.exists(file_path):
            print(f"  [!] File not found: {file_path}. Skipping.")
            continue
            
        try:
            df = pd.read_csv(file_path, header=None, names=column_names)
        except pd.errors.EmptyDataError:
            print(f"  [!] File is empty: {file_path}. Skipping.")
            continue
            
        df_valid = df[df['Is_Valid'] == 1].copy()
        
        if df_valid.empty:
            print(f"  [!] CRITICAL: 0 valid mappings in entire file. Skipping.")
            continue
            
        num_segments = int(df_valid['Segment_ID'].max()) + 1
        print(f"  Detected {num_segments} segments for this hardware configuration.")
        
        total_energies = np.zeros(num_samples)
        total_times = np.zeros(num_samples)

        segments_used = 0

        # --- Skip missing segments instead of crashing ---
        for seg_id in range(num_segments):
            seg_data = df_valid[df_valid['Segment_ID'] == seg_id]
            
            if len(seg_data) == 0:
                print(f"  [!] Warning: 0 valid mappings for Segment {seg_id}. Skipping in sum.")
                continue
                
            seg_energies = seg_data['Energy'].values
            seg_times = seg_data['Time'].values
            
            random_indices = np.random.randint(0, len(seg_data), size=num_samples)
            total_energies += seg_energies[random_indices]
            total_times += seg_times[random_indices]
            
            segments_used += 1
            
        print(f"  Successfully summed {segments_used} out of {num_segments} segments.")

        mu_e = np.mean(total_energies)
        var_e = np.var(total_energies)
        sigma_e = np.std(total_energies)
        cv_e = sigma_e / mu_e   
        fano_e = var_e / mu_e       

        mu_t = np.mean(total_times)
        var_t = np.var(total_times)
        sigma_t = np.std(total_times)
        cv_t = sigma_t / mu_t
        fano_t = var_t / mu_t

        sns.set_theme(style="darkgrid")
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f"Partial-Network Distribution (TOPS: {tops}, BW: {bw} GB/s) [{segments_used}/{num_segments} Segments]", fontsize=16, fontweight='bold')

        sns.histplot(total_energies, bins=50, ax=ax1, color='blue', kde=True)
        ax1.set_title('Total Energy')
        ax1.set_xlabel('Energy (pJ)')
        ax1.set_ylabel('Frequency')
        
        stats_text_e = (f"$\mu$: {mu_e:.2e}\n"
                        f"$\sigma$: {sigma_e:.2e}\n"
                        f"$\sigma/\mu$: {cv_e:.4f}\n"
                        f"Var/$\mu$: {fano_e:.2e}")
        ax1.text(0.95, 0.95, stats_text_e, transform=ax1.transAxes, fontsize=12,
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        sns.histplot(total_times, bins=50, ax=ax2, color='orange', kde=True)
        ax2.set_title('Total Latency')
        ax2.set_xlabel('Time (Clock Cycles)')
        ax2.set_ylabel('Frequency')
        
        stats_text_t = (f"$\mu$: {mu_t:.2e}\n"
                        f"$\sigma$: {sigma_t:.2e}\n"
                        f"$\sigma/\mu$: {cv_t:.4f}\n"
                        f"Var/$\mu$: {fano_t:.2e}")
        ax2.text(0.95, 0.95, stats_text_t, transform=ax2.transAxes, fontsize=12,
                 verticalalignment='top', horizontalalignment='right',
                 bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close(fig) 
        print(f"Plot saved: {plot_path}")

print("\nAll simulations and plotting completed!")