#!/bin/bash
#SBATCH --job-name=eeg-baseline-verify
#SBATCH --account=duant
#SBATCH --partition=short-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/baseline-verify-%j.out

set -euo pipefail

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

export CUDA_VISIBLE_DEVICES=""

echo "===== BASELINE CHECKPOINT VERIFICATION ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start time: $(date)"

python --version

python -u verify_physio_baseline_checkpoint.py \
    checkpoints/physio_baseline_862447

echo "===== ARTIFACT SHA-256 VERIFICATION ====="

sha256sum -c <<'HASHES'
7f0de5e2b96fae11266d0f48e92ba153c82dd15ac4727620fda0aaedc86b894d  checkpoints/physio_baseline_862447/best_model.pth
43984c42843afce6547374ba9313c2391497517a590651ee08c38f111b39488c  checkpoints/physio_baseline_862447/latest_checkpoint.pth
7bfd7951a42672df82bc0cc647cb850a5294d66df06efda32a4469feae6654ac  checkpoints/physio_baseline_862447/training_metrics.csv
HASHES

echo "===== BASELINE VERIFICATION COMPLETED ====="
echo "End time: $(date)"
