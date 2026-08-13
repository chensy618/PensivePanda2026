#!/bin/bash
#SBATCH --account=nn8106k
#SBATCH --job-name=build-uncertainty2026-env
#SBATCH --partition=accel
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/cluster/home/siyan/github/PensivePanda2026/script/logs/build_env_%j.log

# Builds a plain venv (no conda) for the iWildCam uncertainty challenge.
# Submit from anywhere with: sbatch script/install_env.slurm

set -euo pipefail

REPO_DIR=/cluster/home/siyan/github/PensivePanda2026
PROJECT_DIR=/cluster/work/projects/nn8106k/siyan/uncertainty2026
ENV_DIR=$PROJECT_DIR/venv
REQUIREMENTS=$REPO_DIR/student/requirements.txt

module purge
module load NRIS/GPU
module load Python/3.12.3-GCCcore-13.3.0

rm -rf "$ENV_DIR"
python -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"

# Keep pip's cache off the small home quota (20G) and on /cluster/work instead.
export PIP_CACHE_DIR=/cluster/work/projects/nn8106k/siyan/pip_cache
mkdir -p "$PIP_CACHE_DIR"

pip install --upgrade pip setuptools wheel
pip install -r "$REQUIREMENTS"

python - <<'PY'
import torch, torchvision, timm, pandas, numpy, PIL, tqdm
print("torch       ", torch.__version__, "| built for CUDA", torch.version.cuda)
print("torchvision ", torchvision.__version__)
print("timm        ", timm.__version__)
print("pandas      ", pandas.__version__)
print("numpy       ", numpy.__version__)
print("pillow      ", PIL.__version__)
print("cuda available on this build node:", torch.cuda.is_available())
PY

deactivate

echo ""
echo "Environment ready at: $ENV_DIR"
echo "To use it in a training job on the accel/GPU partition:"
echo "  module purge"
echo "  module load NRIS/GPU"
echo "  source $ENV_DIR/bin/activate"
