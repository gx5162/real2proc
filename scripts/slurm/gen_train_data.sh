#!/bin/bash
# Inverse-model training data as a Slurm array: each array task renders ONE shard
# (scripts/gen_train_data.py) of one generator, n samples x 24 views, on one GPU.
# The shard seed is the task's SLURM_JOB_ID (unique per array task), so tasks never
# collide and need no coordination. Generators take turns over the array:
# task i renders GENERATORS[i % len]. For more data, submit again
# (scripts/slurm/repeat_sbatch.sh); a failed task is just one shard fewer.
#
# Budget: ~5 s per sample (24 views, 256 px) on an RTX 5080; assume ~2x on a cluster
# GPU -> 100 samples ~15 min, ~80 MB per shard.
#
# usage (from the repo root; Slurm does not create the log dir):
#   mkdir -p slurm_logs
#   sbatch --array=0-999 scripts/slurm/gen_train_data.sh cabinet drawer door refrigerator \
#       -- -n 100 -o /n/fs/<share>/real2proc/data/synth/objects
#   scripts/slurm/repeat_sbatch.sh 5 sbatch --array=0-999 scripts/slurm/gen_train_data.sh ...
#
# Arguments after -- go to gen_train_data.py.
#SBATCH --job-name=r2p_datagen
#SBATCH --account=gx5162
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail

GENERATORS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do GENERATORS+=("$1"); shift; done
[ $# -gt 0 ] && shift
[ ${#GENERATORS[@]} -gt 0 ] || { echo "usage: gen_train_data.sh GENERATOR... [-- ARGS]" >&2; exit 2; }

TASK="${SLURM_ARRAY_TASK_ID:-0}"
GENERATOR="${GENERATORS[$((TASK % ${#GENERATORS[@]}))]}"
SEED="${SLURM_JOB_ID:?run with sbatch}"
START_TIME=$(date -Iseconds)

source "${CONDA_SH:-/n/fs/pvl-scn-rec/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-real2proc}"

echo "host $(hostname)  task ${TASK}  generator ${GENERATOR}  seed ${SEED}  gpus ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python scripts/gen_train_data.py "${GENERATOR}" --seed "${SEED}" "$@"

echo "${START_TIME} $(date -Iseconds) ${SLURM_NODELIST:-?} ${GENERATOR} ${SEED}" \
    >> "slurm_logs/${SLURM_JOB_NAME:-r2p_datagen}_${SLURM_ARRAY_JOB_ID:-0}_state.log"
