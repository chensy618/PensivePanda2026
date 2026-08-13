#!/bin/bash
#SBATCH --account=nn8106k
#SBATCH --job-name=eval-uncertainty2026
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/cluster/home/siyan/github/PensivePanda2026/script/logs/eval_%j.log

# Evaluates a checkpoint on val: accuracy, ece, nll, brier, misclassification_auroc.
# Uses the venv built by script/install_env.slurm and the checkpoint(s) written by
# script/train.slurm.
#
# Submit from anywhere with: sbatch script/eval.slurm [checkpoint_name]
#   checkpoint_name defaults to model.pt (T=1.0); pass model_temp_scaled.pt for
#   the temperature-scaled checkpoint.
#
# Examples:
#   sbatch script/eval.slurm
#   sbatch script/eval.slurm model_temp_scaled.pt

set -euo pipefail

REPO_DIR=/cluster/home/siyan/github/PensivePanda2026
ENV_DIR=/cluster/work/projects/nn8106k/siyan/uncertainty2026/venv
DATA_ROOT=/cluster/work/projects/nn8106k/siyan/uncertainty2026/data/challenge_data
RUN_DIR=/cluster/work/projects/nn8106k/siyan/uncertainty2026/runs/baseline

CHECKPOINT_NAME=${1:-model.pt}
CHECKPOINT=$RUN_DIR/$CHECKPOINT_NAME

module purge
module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source "$ENV_DIR/bin/activate"

cd "$REPO_DIR"

python -m student.eval \
    --checkpoint "$CHECKPOINT" \
    --data-root "$DATA_ROOT"

deactivate
