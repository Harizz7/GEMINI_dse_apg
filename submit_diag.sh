#!/bin/bash
#SBATCH --job-name=spm_vae_diag
#SBATCH --partition=gpu
#SBATCH --account=ppanda_1750

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:55:00
#SBATCH --output=logs/diag_%j.out
#SBATCH --error=logs/diag_%j.err

# ─────────────────────────────────────────────────────────────────────────
# Reusable diagnostic runner for SPM-VAE debugging.
#
# Usage:
#   sbatch submit_diag.sh [script_name] [extra_args...]
#
# Examples:
#   sbatch submit_diag.sh diag_step1.py
#   sbatch submit_diag.sh diag_step1.py spm_cache/train 2000
#   sbatch submit_diag.sh diag_step2.py
#
# Defaults to diag_step1.py with no extra args if nothing is passed.
# ─────────────────────────────────────────────────────────────────────────

mkdir -p logs

DIAG_SCRIPT="${1:-diag_step1.py}"
shift || true   # drop $1 if present; ignore error if no args given

echo "========================================================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $(hostname)"
echo "GPU:         $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'none detected')"
echo "CPUs:        $SLURM_CPUS_PER_TASK"
echo "Mem:         $SLURM_MEM_PER_NODE MB"
echo "Start time:  $(date)"
echo "Script:      $DIAG_SCRIPT"
echo "Extra args:  $@"
echo "========================================================================"

source venv/bin/activate     # adjust path if your venv is elsewhere

python -u -c "import torch; print('torch', torch.__version__, 'cuda:', torch.cuda.is_available())"

echo ""
echo "=== Running $DIAG_SCRIPT ==="
python -u "$DIAG_SCRIPT" "$@"
EXIT_CODE=$?

echo "========================================================================"
echo "Finished at $(date)"
echo "  exit code : $EXIT_CODE"
echo "========================================================================"

exit $EXIT_CODE
