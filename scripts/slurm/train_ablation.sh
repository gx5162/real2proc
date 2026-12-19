#!/bin/bash
# Train one model of the architecture ablation (scripts/train_ablation.py) as one Slurm
# GPU job.
#
# usage (from the repo root, on the login node; see training.md):
#   sbatch scripts/slurm/train_ablation.sh DATA OUT [ARGS for train_ablation.py]
#   D=/scratch/network/$USER/real2proc/synth/objects; L=/scratch/network/$USER/real2proc/logs
#   sbatch scripts/slurm/train_ablation.sh $D $L/abl_vit_mlp --encoder vit
#   sbatch scripts/slurm/train_ablation.sh $D $L/abl_cnn_mlp --encoder cnn --lr 3e-4 --encoder-lr 1e-4
#   sbatch scripts/slurm/train_ablation.sh $D $L/abl_dipcg --head diffusion --weight-decay 0 \
#       --warmup 500 --schedule constant --grad-clip 0 --eval-every 50000
#
# The protocol (32 x 300 objects, 150k steps, batch 32, seed 0) is train_ablation.py's
# default. Budget on an A100: ViT + MLP 150k steps in 2 h 40 min with its evaluations
# every 10k steps. The job stops itself after 3.3 h (--hours) and saves OUT/last.pt; it
# always starts with --resume, so submit the same line again to continue a longer run
# (same batches as an uncut run), or chain it: sbatch --dependency=afterany:JOBID ...
# A finished run exits at once.
#
# Environment (same as gen_data.sh): CONDA_MODULE (default anaconda3/2025.12),
# CONDA_ENV (default /scratch/network/$USER/envs/real2proc). Pick a GPU type with
# sbatch's own flag, e.g. sbatch --gres=gpu:nvidia_a100:1 scripts/slurm/train_ablation.sh ...
# The DINOv2 and ResNet-50 weights load from data/checkpoints (no internet needed).
#SBATCH --job-name=r2p_ablation
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --output=slurm_logs/%x_%j.out
set -euo pipefail

[ $# -ge 2 ] || { sed -n '5,11p' "$0" >&2; exit 2; }
DATA="$1"; OUT="$2"; shift 2
CONDA_MODULE="${CONDA_MODULE-anaconda3/2025.12}"
CONDA_ENV="${CONDA_ENV:-/scratch/network/${USER}/envs/real2proc}"

[ -n "${CONDA_MODULE}" ] && module load "${CONDA_MODULE}"
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV}"

echo "host $(hostname)  job ${SLURM_JOB_ID:-?}  gpus ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

mkdir -p "${OUT}"
python scripts/train_ablation.py "${DATA}" --out "${OUT}" --hours 3.3 --resume \
    --workers "$(( ${SLURM_CPUS_PER_TASK:-12} - 2 ))" "$@"
