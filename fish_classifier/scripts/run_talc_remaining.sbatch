#!/bin/bash
# Run the two single-seed OzFish ablations on one TALC Tesla T4.
# Prerequisites:
#   1. ~/ENSF519_FinalProject/fish_classifier contains the project code.
#   2. ~/OzFish_full_crops.zip contains the 30,061 selected crops.
#   3. ~/ensf519-venv contains the project dependencies.

#SBATCH --job-name=ozfish-ablations
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail

module purge
module load python/3.12.5
module load cuda/12.4.1

source "$HOME/ensf519-venv/bin/activate"

PROJECT_ROOT="$HOME/ENSF519_FinalProject/fish_classifier"
DATA_ARCHIVE="$HOME/OzFish_full_crops.zip"
JOB_SCRATCH="/scratch/$SLURM_JOB_ID"
CROPS_DIR="$JOB_SCRATCH/crops"
MANIFESTS_DIR="$PROJECT_ROOT/data/manifests"
RUNS_DIR="$PROJECT_ROOT/results/talc_runs"

test -f "$PROJECT_ROOT/pyproject.toml"
test -f "$DATA_ARCHIVE"
mkdir -p "$CROPS_DIR" "$MANIFESTS_DIR" "$RUNS_DIR"

echo "Host: $(hostname)"
echo "Job: $SLURM_JOB_ID"
nvidia-smi

echo "Extracting selected crops to job-local scratch..."
unzip -q "$DATA_ARCHIVE" -d "$CROPS_DIR"

cd "$PROJECT_ROOT"
python scripts/prepare_data.py \
  --data-root "$PROJECT_ROOT/data" \
  --crops-dir "$CROPS_DIR" \
  --output-dir "$MANIFESTS_DIR"

python scripts/train.py resnet18_no_augmentation \
  --seed 519 \
  --data-root "$PROJECT_ROOT/data" \
  --crops-dir "$CROPS_DIR" \
  --manifests-dir "$MANIFESTS_DIR" \
  --output-root "$RUNS_DIR"

python scripts/train.py resnet18_grayscale \
  --seed 519 \
  --data-root "$PROJECT_ROOT/data" \
  --crops-dir "$CROPS_DIR" \
  --manifests-dir "$MANIFESTS_DIR" \
  --output-root "$RUNS_DIR"

tar -czf "$HOME/ozfish_talc_remaining_runs.tar.gz" \
  -C "$RUNS_DIR" \
  resnet18_no_augmentation_seed0519 \
  resnet18_grayscale_seed0519

echo "Completed both ablations. Download: ~/ozfish_talc_remaining_runs.tar.gz"
