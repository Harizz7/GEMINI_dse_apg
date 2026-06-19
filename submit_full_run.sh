#!/bin/bash
#SBATCH --job-name=spm_vae_full
#SBATCH --partition=gpu
#SBATCH --account=ppanda_1750
#SBATCH --gres=gpu:v100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G                         # streaming cache builder keeps peak RAM <1GB
#SBATCH --time=24:00:00                   # gpu partition allows up to 2-00:00:00 (48h)
#SBATCH --output=logs/full_%j.out
#SBATCH --error=logs/full_%j.err

mkdir -p logs

echo "========================================================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $(hostname)"
echo "GPU:         $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'none detected')"
echo "CPUs:        $SLURM_CPUS_PER_TASK"
echo "Mem:         $SLURM_MEM_PER_NODE MB"
echo "Start time:  $(date)"
echo "========================================================================"

# ─── Environment setup ─────────────────────────────────────────────────────
source venv/bin/activate     # adjust path if your venv is elsewhere

python -u -c "import torch; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())"

# ─── Step 1: build cache (skips automatically if spm_cache/ already exists) ──
echo ""
echo "=== STEP 1: Building dataset cache ==="
python -u build_cache.py
CACHE_EXIT=$?

if [ $CACHE_EXIT -ne 0 ]; then
    echo "Cache build failed with exit code $CACHE_EXIT — aborting before training."
    exit $CACHE_EXIT
fi

# ─── Step 1b: convert to consolidated single-file format (skips if data.npy exists) ─
echo ""
echo "=== STEP 1b: Converting cache to consolidated format ==="
python -u convert_cache.py
CONVERT_EXIT=$?

if [ $CONVERT_EXIT -ne 0 ]; then
    echo "Cache conversion failed with exit code $CONVERT_EXIT — aborting before training."
    exit $CONVERT_EXIT
fi

# ─── Step 1c: copy consolidated cache to LOCAL node scratch (TMPDIR) ────────
# Critical for performance: random-access reads on the 29GB+ data.npy files
# over networked storage cause massive readahead amplification (observed:
# 41.5GB read per worker for a 29GB file -- ~14x overhead, epoch taking
# many hours). Local NVMe scratch has ~100x faster random-read latency.
#
# Safety: if $TMPDIR is tmpfs (RAM-backed), copying ~35GB there would exceed
# --mem=12G and OOM-crash the job. Check filesystem type and available space
# first; fall back to the networked path if local scratch isn't usable.
echo ""
echo "=== STEP 1c: Checking local scratch ($TMPDIR) ==="

NEEDED_KB=$(du -sk spm_cache/train/data.npy spm_cache/val/data.npy spm_cache/test/data.npy 2>/dev/null | awk '{s+=$1} END{print s}')
TMPDIR_FSTYPE=$(df -T "$TMPDIR" 2>/dev/null | tail -1 | awk '{print $2}')
TMPDIR_AVAIL_KB=$(df --output=avail "$TMPDIR" 2>/dev/null | tail -1)

echo "  TMPDIR filesystem : $TMPDIR_FSTYPE"
echo "  TMPDIR available  : $((TMPDIR_AVAIL_KB/1024/1024)) GB"
echo "  Cache size needed : $((NEEDED_KB/1024/1024)) GB"

LOCAL_CACHE="spm_cache"   # default: stay on networked storage

if [ "$TMPDIR_FSTYPE" = "tmpfs" ]; then
    echo "  TMPDIR is tmpfs (RAM-backed) -- would exceed --mem=12G. Skipping local copy."
elif [ -z "$TMPDIR_AVAIL_KB" ] || [ "$TMPDIR_AVAIL_KB" -lt "$NEEDED_KB" ]; then
    echo "  Not enough space in TMPDIR. Skipping local copy."
else
    echo "  Copying cache to local scratch..."
    LOCAL_CACHE="$TMPDIR/spm_cache"
    mkdir -p "$LOCAL_CACHE"
    COPY_OK=1
    for split in train val test; do
        mkdir -p "$LOCAL_CACHE/$split"
        if [ -f "spm_cache/$split/data.npy" ]; then
            cp "spm_cache/$split/data.npy" "$LOCAL_CACHE/$split/data.npy" || COPY_OK=0
        fi
    done
    cp spm_cache/norm_stats.json "$LOCAL_CACHE/norm_stats.json" || COPY_OK=0

    if [ "$COPY_OK" -eq 1 ]; then
        echo "  Local cache ready:"
        du -sh "$LOCAL_CACHE"/*/data.npy 2>/dev/null
    else
        echo "  Copy failed -- falling back to networked storage."
        rm -rf "$LOCAL_CACHE"
        LOCAL_CACHE="spm_cache"
    fi
fi

echo "  Using cache root: $LOCAL_CACHE"
export SPM_CACHE_ROOT="$LOCAL_CACHE"

# ─── Step 2: train ─────────────────────────────────────────────────────────
echo ""
echo "=== STEP 2: Training ==="
python -u train_spm.py
TRAIN_EXIT=$?

echo "========================================================================"
echo "Finished at $(date)"
echo "  cache build exit code : $CACHE_EXIT"
echo "  training exit code    : $TRAIN_EXIT"
echo "========================================================================"
echo ""
echo "Outputs:"
echo "  Cache       : spm_cache/"
echo "  Checkpoints : training_checkpoints_v1/best.pth, latest.pth"
echo "  History     : training_checkpoints_v1/history.json"
echo "  Plots       : training_checkpoints_v1/plots/*.png"
echo "  TensorBoard : runs/spm_vae/"

exit $TRAIN_EXIT