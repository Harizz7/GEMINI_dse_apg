#!/bin/bash
#SBATCH --job-name=spm_dataset
#SBATCH --partition=panda
#SBATCH --array=0-2%3                     # 3 configs; all can run simultaneously
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8                 # matches MAX_WORKERS in run_dataset_maker.py
#SBATCH --mem=16G
#SBATCH --time=00:30:00                   # 30min generous headroom for 4 models × 4 batches × 150 runs
#SBATCH --output=logs/config_%a.out       # %a = config_id (array index)
#SBATCH --error=logs/config_%a.err

# ─── Setup ────────────────────────────────────────────────────────────────────
mkdir -p logs

CONFIG_ID=$SLURM_ARRAY_TASK_ID

echo "========================================================================"
echo "Job array ID:  $SLURM_ARRAY_JOB_ID"
echo "Config ID:     $CONFIG_ID"
echo "Hostname:      $(hostname)"
echo "CPUs:          $SLURM_CPUS_PER_TASK"
echo "Start time:    $(date)"
echo "========================================================================"

# ─── Run ──────────────────────────────────────────────────────────────────────
python -u run_dataset_maker.py $CONFIG_ID
EXIT_CODE=$?

echo "========================================================================"
echo "Config $CONFIG_ID finished at $(date) with exit code $EXIT_CODE"
echo "========================================================================"

exit $EXIT_CODE