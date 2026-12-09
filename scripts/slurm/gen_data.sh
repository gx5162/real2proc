#!/bin/bash
# Train + test dataset in DI-PCG layout (synth/objects/datagen.py) on Slurm, one command.
#
# usage (from the repo root, on the login node; see training.md):
#   scripts/slurm/gen_data.sh OUT [NUM_TASKS [GENERATOR...]] [-- ARGS for gen_data.py]
#   scripts/slurm/gen_data.sh /scratch/network/$USER/real2proc/synth/objects
# -> default: all 32 generators, 320 tasks x 30 samples = 9600 samples, 300 per
#    generator (270 train + 30 test), ~9 GB, ~480k files.
#   scripts/slurm/gen_data.sh OUT 40 cabinet drawer door refrigerator -- -n 100
# -> 40 tasks x 100 samples, 1000 per generator.
# Without -n in ARGS, each task renders SAMPLES_PER_TASK samples (default 30).
#
# Set up for Princeton's Adroit (the environment variables below change it):
#   CONDA_MODULE  module that provides conda (default anaconda3/2025.12; "" = none)
#   CONDA_ENV     the real2proc env: a name or a path. Default
#                 /scratch/network/$USER/envs/real2proc: Adroit's home (9.3 GiB) is too
#                 small for bpy + torch + Infinigen, so create it there with
#                 conda env create -p /scratch/network/$USER/envs/real2proc -f envs/real2proc.yml
#   GPU_TYPE      a GPU type for --gres (nvidia_a100, nvidia_a40, 3g.20gb: an A100 slice);
#                 default any free GPU
#   ACCOUNT       Slurm account (default none: Adroit uses your default, "student")
#   NUM_TASKS must be at most the cluster's MaxArraySize (3000 on Adroit). Adroit has
#   few GPUs (4 A100 + 2 A40 + 8 A100 slices, shared), so fewer, longer tasks (more
#   samples per task with -n, and a longer --time) queue less.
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
# Budget: ~5 s per sample (24 views, 256 px) on an RTX 5080, ~0.9 MB per sample; assume
# up to ~2x on a cluster GPU. A default task (30 samples) takes ~3-5 min plus Blender's
# start; the default run is ~13-27 GPU-hours: ~3-5 h with 5-7 GPUs at once.
#SBATCH --job-name=r2p_datagen
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail

[ $# -ge 1 ] || { sed -n '4,12p' "$0" >&2; exit 2; }
OUT="$1"; shift
NUM_TASKS=320
if [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]]; then NUM_TASKS="$1"; shift; fi
GENERATORS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do GENERATORS+=("$1"); shift; done
[ $# -gt 0 ] && shift
if [ ${#GENERATORS[@]} -eq 0 ]; then  # default: every generator with a schema
    for f in src/real2proc/procgen/schemas/*.json; do GENERATORS+=("$(basename "$f" .json)"); done
fi
case " $* " in
    *" -n "* | *" --num "* | *" --num="*) ;;
    *) set -- -n "${SAMPLES_PER_TASK:-30}" "$@" ;;
esac
CONDA_MODULE="${CONDA_MODULE-anaconda3/2025.12}"
CONDA_ENV="${CONDA_ENV:-/scratch/network/${USER}/envs/real2proc}"
ACCOUNT_ARGS=(); [ -n "${ACCOUNT:-}" ] && ACCOUNT_ARGS=(--account="${ACCOUNT}")
GRES="gpu:${GPU_TYPE:+${GPU_TYPE}:}1"
activate() {
    [ -n "${CONDA_MODULE}" ] && module load "${CONDA_MODULE}"
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV}"
}

# ---- run directly: submit the array (this script) and the index job
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    mkdir -p slurm_logs "${OUT}"
    ARRAY=$(sbatch --parsable --array="0-$((NUM_TASKS - 1))" --export=ALL --gres="${GRES}" \
        "${ACCOUNT_ARGS[@]}" "$0" "${OUT}" "${NUM_TASKS}" "${GENERATORS[@]}" -- "$@")
    ARRAY="${ARRAY%%;*}"
    INDEX=$(sbatch --parsable --dependency="afterany:${ARRAY}" --job-name=r2p_index \
        "${ACCOUNT_ARGS[@]}" --time=00:30:00 --cpus-per-task=1 --mem=8G \
        --output=slurm_logs/%x_%j.out --export=ALL \
        --wrap="CONDA_MODULE='${CONDA_MODULE}' CONDA_ENV='${CONDA_ENV}'; $(declare -f activate); activate && python scripts/gen_data.py --index-only -o '${OUT}'")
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

activate

echo "host $(hostname)  task ${TASK}  ${GENERATOR} ${SPLIT}  seed ${SEED}  gpus ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python scripts/gen_data.py "${GENERATOR}" --seed "${SEED}" --split "${SPLIT}" \
    -o "${OUT}" --no-index "$@"

echo "${START_TIME} $(date -Iseconds) ${SLURM_NODELIST:-?} ${GENERATOR} ${SPLIT} ${SEED}" \
    >> "slurm_logs/${SLURM_JOB_NAME:-r2p_datagen}_${SLURM_ARRAY_JOB_ID:-0}_state.log"
