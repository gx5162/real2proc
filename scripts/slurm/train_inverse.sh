#!/bin/bash
# Train the C1 inverse model (scripts/train_inverse.py) as one Slurm GPU job.
#
# usage (from the repo root, on the login node; see training.md):
#   sbatch scripts/slurm/train_inverse.sh DATA OUT [ARGS for train_inverse.py]
#   sbatch scripts/slurm/train_inverse.sh /scratch/network/$USER/real2proc/synth/objects \
#       /scratch/network/$USER/real2proc/logs/c1_all --steps 150000 --ema-decay 0.9999
#
# Budget: ~19 steps/s at batch 32 on an RTX 5080 (logs/c1_all: 10k steps in 529 s), an
# A100 about as fast or faster: 150k steps ~2-3 h. For the default dataset (32 x 300
# objects, 230k views) that is ~20 passes; more steps mostly overfit (watch the test
# mae in the log). The --time below (8 h) leaves a wide margin.
#
# train_inverse.py saves its checkpoint (OUT/last.pt) only at the end: a job stopped by
# --time keeps nothing, so keep --time well above the expected run time.
#
# Environment (same as gen_data.sh): CONDA_MODULE (default anaconda3/2025.12),
# CONDA_ENV (default /scratch/network/$USER/envs/real2proc). Pick a GPU type with
# sbatch's own flag, e.g. sbatch --gres=gpu:nvidia_a100:1 scripts/slurm/train_inverse.sh ...
# The DINOv2 weights load from data/checkpoints/dinov2 (no internet needed).
#SBATCH --job-name=r2p_train
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail

[ $# -ge 2 ] || { sed -n '4,7p' "$0" >&2; exit 2; }
DATA="$1"; OUT="$2"; shift 2
CONDA_MODULE="${CONDA_MODULE-anaconda3/2025.12}"
CONDA_ENV="${CONDA_ENV:-/scratch/network/${USER}/envs/real2proc}"

[ -n "${CONDA_MODULE}" ] && module load "${CONDA_MODULE}"
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

echo "host $(hostname)  job ${SLURM_JOB_ID:-?}  gpus ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

mkdir -p "${OUT}"
python scripts/train_inverse.py "${DATA}" --out "${OUT}" \
    --workers "$(( ${SLURM_CPUS_PER_TASK:-8} - 1 ))" "$@"
