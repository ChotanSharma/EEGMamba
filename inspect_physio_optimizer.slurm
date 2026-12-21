#!/bin/bash
#SBATCH --job-name=eeg-optim-inspect
#SBATCH --account=duant
#SBATCH --partition=short-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/optimizer-inspect-%j.out

set -euo pipefail

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

export CUDA_VISIBLE_DEVICES=""

echo "===== OPTIMIZER DIAGNOSTIC JOB ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start time: $(date)"

python --version

python -u inspect_physio_optimizer.py \
    checkpoints/physio_baseline_862447/latest_checkpoint.pth

echo "===== OPTIMIZER DIAGNOSTIC JOB COMPLETED ====="
echo "End time: $(date)"
