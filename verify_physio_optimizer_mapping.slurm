#!/bin/bash
#SBATCH --job-name=eeg-optim-map
#SBATCH --account=duant
#SBATCH --partition=short-gpu
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/optimizer-mapping-%j.out

set -euo pipefail

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

echo "===== OPTIMIZER MAPPING VERIFICATION JOB ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start time: $(date)"

git rev-parse HEAD
git status --short

nvidia-smi
python --version

python -u verify_physio_optimizer_mapping.py \
    checkpoints/physio_baseline_862447/latest_checkpoint.pth

echo "===== OPTIMIZER MAPPING JOB COMPLETED ====="
echo "End time: $(date)"
