#!/bin/bash
# Train + test dataset in DI-PCG layout (synth/objects/datagen.py) on Slurm, one command.
#
# usage (from the repo root, on the login node):
#   scripts/slurm/gen_data.sh OUT NUM_TASKS GENERATOR... [-- ARGS for gen_data.py]
#   scripts/slurm/gen_data.sh /n/fs/<share>/real2proc/data/synth/objects 1000 \
#       cabinet drawer door refrigerator -- -n 100
# -> 1000 tasks x 100 samples = 100k samples, 25k per generator, 10% of them test.
#
# Run directly, the script submits itself as an array of NUM_TASKS GPU tasks, plus an
# index job that runs after every task has ended (also failed ones) and writes the list
# files, params_dict.txt and generators.json (gen_data.py --index-only). Submitting
# again into the same OUT adds data; the new index job re-lists everything.
#
# As an array task, it renders n samples of one generator (gen_data.py --no-index).
# The task seed is SLURM_JOB_ID (unique per array task), so tasks never collide.
# Generators take turns: task i renders GENERATORS[i % G]. Every TEST_EVERY-th round of
# G tasks (environment, default 10, i.e. 10% of objects) is the test split, so each
# generator gets the same train / test ratio.
#
# Budget: ~5 s per sample (24 views, 256 px) on an RTX 5080; assume ~2x on a cluster
# GPU -> 100 samples ~15 min, ~90 MB.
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

[ $# -ge 3 ] || { sed -n '4,7p' "$0" >&2; exit 2; }
OUT="$1"; NUM_TASKS="$2"; shift 2
GENERATORS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do GENERATORS+=("$1"); shift; done
[ $# -gt 0 ] && shift
CONDA_SH="${CONDA_SH:-/n/fs/pvl-scn-rec/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-real2proc}"

# ---- run directly: submit the array (this script) and the index job
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    mkdir -p slurm_logs "${OUT}"
    ARRAY=$(sbatch --parsable --array="0-$((NUM_TASKS - 1))" --export=ALL \
        "$0" "${OUT}" "${NUM_TASKS}" "${GENERATORS[@]}" -- "$@")
    ARRAY="${ARRAY%%;*}"
    INDEX=$(sbatch --parsable --dependency="afterany:${ARRAY}" --job-name=r2p_index \
        --account=gx5162 --time=00:30:00 --cpus-per-task=1 --mem=8G \
        --output=slurm_logs/%x_%j.out \
        --wrap="source '${CONDA_SH}' && conda activate '${CONDA_ENV}' && python scripts/gen_data.py --index-only -o '${OUT}'")
    echo "render array ${ARRAY} (${NUM_TASKS} tasks), index job ${INDEX%%;*} -> ${OUT}"
    exit 0
fi

# ---- array task: render n samples of one generator
TASK="${SLURM_ARRAY_TASK_ID}"
G=${#GENERATORS[@]}
GENERATOR="${GENERATORS[$((TASK % G))]}"
TEST_EVERY="${TEST_EVERY:-10}"
SPLIT=train
[ $(( (TASK / G) % TEST_EVERY )) -eq $((TEST_EVERY - 1)) ] && SPLIT=test
SEED="${SLURM_JOB_ID}"
START_TIME=$(date -Iseconds)

source "${CONDA_SH}"
conda activate "${CONDA_ENV}"

echo "host $(hostname)  task ${TASK}  ${GENERATOR} ${SPLIT}  seed ${SEED}  gpus ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python scripts/gen_data.py "${GENERATOR}" --seed "${SEED}" --split "${SPLIT}" \
    -o "${OUT}" --no-index "$@"

echo "${START_TIME} $(date -Iseconds) ${SLURM_NODELIST:-?} ${GENERATOR} ${SPLIT} ${SEED}" \
    >> "slurm_logs/${SLURM_JOB_NAME:-r2p_datagen}_${SLURM_ARRAY_JOB_ID:-0}_state.log"
