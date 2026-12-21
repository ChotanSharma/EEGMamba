#!/bin/bash
#SBATCH --job-name=eeg-physio-baseline
#SBATCH --account=duant
#SBATCH --partition=short-gpu
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/physio-baseline-%j.out

set -euo pipefail

module load miniconda3/25.5.1
source "$(conda info --base)/etc/profile.d/conda.sh"

conda activate /mnt/projects/duant_project/chotan_project/conda_envs/eegmamba

cd /mnt/projects/duant_project/chotan_project/EEGMamba

echo "===== EEGMAMBA 50-EPOCH BASELINE ====="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start time: $(date)"

echo "===== GIT VERSION ====="
git rev-parse HEAD
git status --short

echo "===== GPU INFORMATION ====="
nvidia-smi

echo "===== SOFTWARE ENVIRONMENT ====="
python --version
python -m pip show torch mamba-ssm causal-conv1d

MODEL_DIR="checkpoints/physio_baseline_${SLURM_JOB_ID}"

echo "===== EXPERIMENT OUTPUT DIRECTORY ====="
echo "$MODEL_DIR"

echo "===== STARTING TRAINING ====="

python -u finetune_main_clipper.py \
    --downstream_dataset PhysioNet-MI \
    --datasets_dir /mnt/projects/duant_project/chotan_project/datasets/PhysioNet-MI/processed \
    --foundation_dir pretrained_weights/pretrained_weights.pth \
    --model_dir "$MODEL_DIR" \
    --cuda 0 \
    --epochs 50 \
    --batch_size 32 \
    --num_of_classes 4 \
    --num_workers 0 \
    --lr 0.0001 \
    --seed 3407 \
    --weight_decay 0.05 \
    --optimizer AdamW \
    --clip_value 1 \
    --dropout 0.1 \
    --label_smoothing 0.1 \
    --classifier all_patch_reps \
    --skip_test

echo "===== GENERATED FILES ====="
ls -lh "$MODEL_DIR"

echo "===== BASELINE TRAINING COMPLETED ====="
echo "End time: $(date)"
