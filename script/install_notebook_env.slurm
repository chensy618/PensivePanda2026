#!/bin/bash
#SBATCH --account=nn8106k
#SBATCH --job-name=install-notebook-env
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/cluster/home/siyan/github/PensivePanda2026/script/logs/install_notebook_env_%j.log

# Builds a standalone venv for the analysis notebook (pandas/matplotlib/jupyter/
# ipykernel only -- no torch, no GPU needed since the notebook just reads the
# JSON/CSV that training jobs already produced).
#
# Deliberately separate from the training venv (script/install_env.slurm):
# that one is built on the accel partition and its Python is aarch64-only
# (Grace-Hopper nodes), so it can't run on login/small/large (x86_64) nodes at
# all. This venv targets the small partition's plain x86_64 instead, so the
# notebook doesn't need a GPU allocation or an ARM-compatible session.
#
# Submit from anywhere with: sbatch script/install_notebook_env.slurm

set -euo pipefail

REPO_DIR=/cluster/home/siyan/github/PensivePanda2026
ENV_DIR=/cluster/work/projects/nn8106k/siyan/uncertainty2026/analysis_venv
REQUIREMENTS=$REPO_DIR/notebooks/requirements.txt

module purge
module load NRIS/CPU
module load Python/3.12.3-GCCcore-13.3.0

rm -rf "$ENV_DIR"
python -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"

export PIP_CACHE_DIR=/cluster/work/projects/nn8106k/siyan/pip_cache
mkdir -p "$PIP_CACHE_DIR"

pip install --upgrade pip setuptools wheel
pip install -r "$REQUIREMENTS"
python -m ipykernel install --user --name uncertainty2026-analysis --display-name "uncertainty2026 (analysis)"

deactivate

echo ""
echo "Analysis venv ready at: $ENV_DIR"
echo "Jupyter kernel registered as: uncertainty2026 (analysis)"
echo "In VSCode: open the notebook, click the kernel picker (top right), select 'uncertainty2026 (analysis)'."
