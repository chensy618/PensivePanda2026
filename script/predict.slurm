#!/bin/bash
#SBATCH --account=nn8106k
#SBATCH --job-name=predict-uncertainty2026
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/cluster/home/siyan/github/PensivePanda2026/script/logs/predict_%j.log

# Generates submission.csv (test_public + test_private) from a checkpoint.
# Uses the venv built by script/install_env.slurm and the checkpoint(s) written by
# script/train.slurm. Output is written into the repo root (this git checkout),
# not the /cluster/work data area.
#
# Submit from anywhere with: sbatch script/predict.slurm [checkpoint_name] [output_name]
#   checkpoint_name defaults to model.pt (T=1.0); pass model_temp_scaled.pt for
#   the temperature-scaled checkpoint.
#   output_name defaults to submission.csv.
#
# Examples:
#   sbatch script/predict.slurm
#   sbatch script/predict.slurm model_temp_scaled.pt
#   sbatch script/predict.slurm model_temp_scaled.pt submission_temp_scaled.csv

set -euo pipefail

REPO_DIR=/cluster/home/siyan/github/PensivePanda2026
ENV_DIR=/cluster/work/projects/nn8106k/siyan/uncertainty2026/venv
DATA_ROOT=/cluster/work/projects/nn8106k/siyan/uncertainty2026/data/challenge_data
RUN_DIR=/cluster/work/projects/nn8106k/siyan/uncertainty2026/runs/baseline

CHECKPOINT_NAME=${1:-model.pt}
OUTPUT_NAME=${2:-submission.csv}
CHECKPOINT=$RUN_DIR/$CHECKPOINT_NAME
OUTPUT=$REPO_DIR/$OUTPUT_NAME

module purge
module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0
source "$ENV_DIR/bin/activate"

cd "$REPO_DIR"

python -m student.predict \
    --checkpoint "$CHECKPOINT" \
    --data-root "$DATA_ROOT" \
    --output "$OUTPUT"

deactivate

echo ""
echo "Submission written to: $OUTPUT"
