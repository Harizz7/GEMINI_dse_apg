import os
import matplotlib
matplotlib.use('Agg') # Forces headless mode (no GUI required)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

column_names = ['Row_Type', 'Segment_ID', 'Is_Valid', 'Energy', 'Time', 'Placements', 'Partitions']
print("Loading data...")
df = pd.read_csv("random_data.csv", header=None, names=column_names)

# Filter out the invalid (-1) mappings
df_valid = df[df['Is_Valid'] == 1].copy()
print(f"Total valid rows remaining: {len(df_valid)} out of {len(df)}")

if df_valid.empty:
    print("CRITICAL ERROR: 0 valid mappings in the entire file. Cannot run simulation.")
    exit()

# Find the highest Segment_ID dynamically
num_segments = int(df_valid['Segment_ID'].max()) + 1
print(f"Detected {num_segments} total segments in the data.")

num_samples = 400000

# Pre-process the segments
valid_segments_data = []
possible_combos = 1

for seg_id in range(num_segments):
    seg_data = df_valid[df_valid['Segment_ID'] == seg_id]
    
    if len(seg_data) == 0:
        print(f"  [!] Warning: No valid mappings found for Segment {seg_id}. Skipping in combination.")
        continue
        
    valid_segments_data.append({
        'id': seg_id,
        'energies': seg_data['Energy'].values,
        'times': seg_data['Time'].values,
        'count': len(seg_data)
    })
    
    # Track the maximum possible unique combinations
    possible_combos *= len(seg_data)

num_segments_used = len(valid_segments_data)
if num_segments_used == 0:
    print("CRITICAL ERROR: No valid segments available to simulate.")
    exit()

# Cap the requested samples if the physical search space is smaller
actual_samples = min(num_samples, possible_combos)
print(f"Targeting {actual_samples} UNIQUE combinations (out of {possible_combos} mathematically possible).")

# Generate a matrix of unique indices
unique_combinations = np.empty((0, num_segments_used), dtype=np.int32)

print("Generating unique combinations array...")
while len(unique_combinations) < actual_samples:
    needed = actual_samples - len(unique_combinations)
    # Generate a slightly larger batch to account for potential duplicates
    generate_count = int(needed * 1.1) 
    
    new_combos = np.zeros((generate_count, num_segments_used), dtype=np.int32)
    
    for i, seg_info in enumerate(valid_segments_data):
        new_combos[:, i] = np.random.randint(0, seg_info['count'], size=generate_count)
        
    # Stack the new batch and drop any duplicated rows
    unique_combinations = np.vstack((unique_combinations, new_combos))
    unique_combinations = np.unique(unique_combinations, axis=0)

# Truncate to the exact amount requested
unique_combinations = unique_combinations[:actual_samples]
print(f"Successfully generated {len(unique_combinations)} unique mappings.")

# Map the unique indices back to their actual Energy and Time values
total_energies = np.zeros(actual_samples)
total_times = np.zeros(actual_samples)

for i, seg_info in enumerate(valid_segments_data):
    indices = unique_combinations[:, i]
    total_energies += seg_info['energies'][indices]
    total_times += seg_info['times'][indices]

print("Simulation complete. Generating plots...")

# Plotting
sns.set_theme(style="darkgrid")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

fig.suptitle(f"Unique Partial-Network Distribution [{num_segments_used}/{num_segments} Segments]", fontsize=16, fontweight='bold')

sns.histplot(total_energies, bins=50, ax=ax1, color='blue', kde=True)
ax1.set_title(f'Total Energy ({actual_samples} unique samples)')
ax1.set_xlabel('Total Energy (pJ)')
ax1.set_ylabel('Frequency')

sns.histplot(total_times, bins=50, ax=ax2, color='orange', kde=True)
ax2.set_title(f'Total Latency ({actual_samples} unique samples)')
ax2.set_xlabel('Total Time (Clock Cycles)')
ax2.set_ylabel('Frequency')

plot_dir = "plots"
os.makedirs(plot_dir, exist_ok=True)

save_path = os.path.join(plot_dir, "histograms.png")
plt.savefig(save_path, dpi=300, bbox_inches='tight')

print(f"Plot successfully saved to: {save_path}")