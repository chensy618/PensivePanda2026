#!/bin/bash
#SBATCH --account=nn8106k
#SBATCH --job-name=train-uncertainty2026-baseline
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/cluster/home/siyan/github/PensivePanda2026/script/logs/train_%j.log

# Trains the ResNet-50 baseline for the iWildCam uncertainty challenge.
# Uses the venv built by script/install_env.slurm.
# Submit from anywhere with: sbatch script/train.slurm

set -euo pipefail

REPO_DIR=/cluster/home/siyan/github/PensivePanda2026
ENV_DIR=/cluster/work/projects/nn8106k/siyan/uncertainty2026/venv
DATA_ROOT=/cluster/work/projects/nn8106k/siyan/uncertainty2026/data/challenge_data
OUTPUT_DIR=/cluster/work/projects/nn8106k/siyan/uncertainty2026/runs/baseline

module purge
module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source "$ENV_DIR/bin/activate"

cd "$REPO_DIR"

python -m student.train \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUTPUT_DIR" \
    --epochs 30 \
    --batch-size 32 \
    --lr 1e-4 \
    --head-lr 1e-3 \
    --patience 3 \
    --num-workers 8

deactivate

echo ""
echo "Checkpoints written to: $OUTPUT_DIR"
echo "  model.pt              (T = 1.0)"
echo "  model_temp_scaled.pt  (learned temperature)"
