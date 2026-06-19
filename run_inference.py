import torch
import numpy as np
import json
import os
import math

# Import the exact model architecture and dataset from your v4 training script
try:
    import train_spm_v4 as spm
except ImportError:
    try:
        import train_spm_v3 as spm # Fallback just in case you didn't rename the file
        print("[Warning] Loaded train_spm_v3.py because train_spm_v4.py wasn't found.")
    except ImportError:
        print("Error: Ensure your training script (train_spm_v4.py) is in the same directory.")
        exit(1)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 1. Load Normalizer Stats
cache_root = os.environ.get("SPM_CACHE_ROOT", "spm_cache")
norm_path = os.path.join(cache_root, "norm_stats.json")
try:
    with open(norm_path, 'r') as f:
        norm_stats = json.load(f)
    mu_e, sig_e = norm_stats["mu_e"], norm_stats["sigma_e"]
    mu_d, sig_d = norm_stats["mu_d"], norm_stats["sigma_d"]
except Exception as e:
    print(f"Failed to load normalizer stats: {e}")
    exit(1)

# Function to reverse the np.log1p and z-score scaling
def denorm_edp(e_norm, d_norm):
    e_real = math.expm1((e_norm * sig_e) + mu_e)
    d_real = math.expm1((d_norm * sig_d) + mu_d)
    return e_real, d_real

# 2. Load Test Dataset
# Prefer the 250k balanced test set you just built, fallback to raw test cache
test_dir = os.path.join(cache_root, "v4_balanced_250k", "test")
if not os.path.exists(test_dir):
    test_dir = os.path.join(cache_root, "test")
    
if not os.path.exists(test_dir):
    print(f"Error: Test cache not found at {test_dir}")
    exit(1)
    
print(f"Loading test dataset from {test_dir}...")
test_ds = spm.ArrayDataset(spm.load_cache(test_dir, mmap=True))
print(f"Test dataset loaded with {len(test_ds):,} samples.")

# 3. Load Model Checkpoint
ckpt_path = "training_checkpoints_v4/best.pth"
print(f"Loading checkpoint from {ckpt_path}...\n")
try:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
except FileNotFoundError:
    print(f"Checkpoint not found at {ckpt_path}. Ensure the path is correct.")
    exit(1)

# Initialize model using the saved config
model = spm.SPMVAE(ckpt["config"]).to(device)
model.load_state_dict(ckpt["model_state"])
model.eval()

# 4. Run Inference on a few samples
# Pick 3 samples that have N_L >= 2 to make the mapping interesting
samples_to_show = 3
shown = 0

with torch.no_grad():
    for i in range(len(test_ds)):
        if shown >= samples_to_show:
            break
            
        sample = test_ds[i]
        nl = sample["layer_mask"].sum().item()
        nc = sample["core_mask"].sum().item()
        
        # Skip single-layer models so we can see actual routing and placement behavior
        if nl < 2: 
            continue 
            
        # Prepare batch of size 1
        batch = spm.array_collate_fn([sample])
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # Forward pass (tau=0.1 aligns with evaluation temperatures)
        out = model(batch, tau=0.1, training=False)
        
        # --- EXTRACT PREDICTIONS ---
        
        # Energy / Latency
        e_gt, d_gt = denorm_edp(sample["e_norm"].item(), sample["d_norm"].item())
        e_pred, d_pred = denorm_edp(out["e_hat"][0].item(), out["d_hat"][0].item())
        
        # T (Partitioning) -> Model outputs sigmoid values between 0 and 1
        T_gt = batch["T"][0, :nl].cpu().numpy()
        T_pred = out["raw_T"][0, :nl].cpu().numpy()
        
        # D (DRAM Routing) -> Shift argmax back to the [-2, 3] domain
        D_gt = batch["D_raw_int"][0, :nl].cpu().numpy()
        D_pred_classes = out["logits_D"][0, :nl].argmax(dim=-1).cpu().numpy()
        D_pred = D_pred_classes - 2
        dfree = batch["d_free"][0, :nl].cpu().numpy()
        
        # P (Core Placement) -> Argmax gives the predicted layer number for each core
        P_gt = batch["layerno_gt"][0, :nc].cpu().numpy()
        P_pred = out["logits_P"][0, :nc].argmax(dim=-1).cpu().numpy()
        
        # --- PRINT RESULTS ---
        print("="*80)
        print(f"Sample Index {i} | N_L = {nl} | N_C = {nc}")
        print("-" * 80)
        print(f"[Predictor: Energy & Latency]")
        print(f"  Energy (pJ):      GT = {e_gt:14,.0f} | Pred = {e_pred:14,.0f} | Error = {abs(e_gt-e_pred)/e_gt:.1%}")
        print(f"  Latency (cycles): GT = {d_gt:14,.0f} | Pred = {d_pred:14,.0f} | Error = {abs(d_gt-d_pred)/d_gt:.1%}")
        
        print(f"\n[T: Partitioning (B, C, H, W fractions)]")
        for l in range(nl):
            print(f"  L{l:02d}: GT = [{T_gt[l][0]:.3f}, {T_gt[l][1]:.3f}, {T_gt[l][2]:.3f}, {T_gt[l][3]:.3f}]  |  "
                  f"Pred = [{T_pred[l][0]:.3f}, {T_pred[l][1]:.3f}, {T_pred[l][2]:.3f}, {T_pred[l][3]:.3f}]")
                  
        print(f"\n[D: DRAM Routing (Classes -2 to 3) showing Free slots only]")
        for l in range(nl):
            gt_str = [f"{D_gt[l][s]:2d}" if dfree[l][s] else " --" for s in range(3)]
            pr_str = [f"{D_pred[l][s]:2d}" if dfree[l][s] else " --" for s in range(3)]
            print(f"  L{l:02d}: GT = [{', '.join(gt_str)}] | Pred = [{', '.join(pr_str)}]")
            
        print(f"\n[P: Core to Layer Assignment (0 to {nl-1})]")
        print(f"  GT:   {P_gt}")
        print(f"  Pred: {P_pred}")
        
        shown += 1