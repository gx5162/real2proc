#!/bin/bash
# Train + test dataset in DI-PCG layout (synth/objects/datagen.py) on Slurm, one command.
#
# usage (from the repo root, on the login node; see training.md):
#   scripts/slurm/gen_data.sh OUT [NUM_TASKS [GENERATOR...]] [-- ARGS for gen_data.py]
#   scripts/slurm/gen_data.sh /scratch/network/$USER/real2proc/synth/objects
# -> default: all 32 generators, 64 tasks x 150 samples = 9600 samples, 300 per
#    generator (270 train + 30 test), ~9 GB, ~480k files.
#   scripts/slurm/gen_data.sh OUT 8 cabinet drawer door refrigerator -- -n 500
# -> 8 tasks x 500 samples, 1000 per generator.
# Without -n in ARGS, each task renders SAMPLES_PER_TASK samples (default 150).
# Use NUM_TASKS = a multiple of the number of generators, so each gets the same count.
#
# Set up for Princeton's Adroit; environment variables:
#   CONDA_MODULE  module that provides conda (default anaconda3/2025.12; "" = none)
#   CONDA_ENV     env name or path. Default /scratch/network/$USER/envs/real2proc: Adroit's
#                 home is too small for bpy + torch + Infinigen. Create it with
#                 conda env create -p /scratch/network/$USER/envs/real2proc -f envs/real2proc.yml
#   GPU_TYPE      a GPU type for --gres (nvidia_a100, nvidia_a40, 3g.20gb); default any
#   ACCOUNT       Slurm account (default: your default account)
#   TEST_EVERY    each task renders n / TEST_EVERY samples as test (default 10, i.e. 10%)
# Every array task counts against the QOS's per-user submit limit (MaxSubmitPU), so keep
# NUM_TASKS + 1 below it: fewer, longer tasks.
#
# Run directly, the script submits itself as an array of NUM_TASKS GPU tasks, plus an
# index job (gen_data.py --index-only) after every task has ended. Submitting again into
# the same OUT adds data. Task i renders GENERATORS[i % G] with seed SLURM_JOB_ID (unique
# per array task); its test part uses seed + 1000000000, so seeds never collide.
#
# Budget: ~6-8 s per sample (24 views, 256 px) on Adroit's A100s, ~0.9 MB per sample, plus
# a one-time OptiX compile per node (~5 min). A default task takes ~15-20 min. A 2 h --time
# lands in Adroit's gpu-short QOS; 1 h would land in gpu-test, which allows only 10 jobs.
#SBATCH --job-name=r2p_datagen
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail

[ $# -ge 1 ] || { sed -n '4,12p' "$0" >&2; exit 2; }
OUT="$1"; shift
NUM_TASKS=64
if [ $# -gt 0 ] && [[ "$1" =~ ^[0-9]+$ ]]; then NUM_TASKS="$1"; shift; fi
GENERATORS=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do GENERATORS+=("$1"); shift; done
[ $# -gt 0 ] && shift
if [ ${#GENERATORS[@]} -eq 0 ]; then  # default: every generator with a schema
    for f in src/real2proc/procgen/schemas/*.json; do GENERATORS+=("$(basename "$f" .json)"); done
fi
NUM="${SAMPLES_PER_TASK:-150}"  # -n / --num in ARGS overrides it; kept out of ARGS
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        -n | --num) NUM="$2"; shift 2 ;;
        --num=*) NUM="${1#--num=}"; shift ;;
        *) ARGS+=("$1"); shift ;;
    esac
done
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
        "${ACCOUNT_ARGS[@]}" "$0" "${OUT}" "${NUM_TASKS}" "${GENERATORS[@]}" -- -n "${NUM}" "${ARGS[@]}")
    ARRAY="${ARRAY%%;*}"
    INDEX=$(sbatch --parsable --dependency="afterany:${ARRAY}" --job-name=r2p_index \
        "${ACCOUNT_ARGS[@]}" --time=00:30:00 --cpus-per-task=1 --mem=8G \
        --output=slurm_logs/%x_%j.out --export=ALL \
        --wrap="CONDA_MODULE='${CONDA_MODULE}' CONDA_ENV='${CONDA_ENV}'; $(declare -f activate); activate && python scripts/gen_data.py --index-only -o '${OUT}'")
    echo "render array ${ARRAY} (${NUM_TASKS} tasks x ${NUM} samples), index job ${INDEX%%;*} -> ${OUT}"
    exit 0
fi

# ---- array task: render n samples of one generator
TASK="${SLURM_ARRAY_TASK_ID}"
G=${#GENERATORS[@]}
GENERATOR="${GENERATORS[$((TASK % G))]}"
TEST_EVERY="${TEST_EVERY:-10}"
NUM_TEST=$((NUM / TEST_EVERY))
NUM_TRAIN=$((NUM - NUM_TEST))
SEED="${SLURM_JOB_ID}"
START_TIME=$(date -Iseconds)

activate

echo "host $(hostname)  task ${TASK}  ${GENERATOR} ${NUM_TRAIN} train + ${NUM_TEST} test  seed ${SEED}  gpus ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

STATUS=0
python scripts/gen_data.py "${GENERATOR}" --seed "${SEED}" --split train -n "${NUM_TRAIN}" \
    -o "${OUT}" --no-index "${ARGS[@]}" || STATUS=$?
if [ "${NUM_TEST}" -gt 0 ]; then
    python scripts/gen_data.py "${GENERATOR}" --seed $((SEED + 1000000000)) --split test \
        -n "${NUM_TEST}" -o "${OUT}" --no-index "${ARGS[@]}" || STATUS=$?
fi

echo "${START_TIME} $(date -Iseconds) ${SLURM_NODELIST:-?} ${GENERATOR} ${NUM_TRAIN}+${NUM_TEST} ${SEED} exit ${STATUS}" \
    >> "slurm_logs/${SLURM_JOB_NAME:-r2p_datagen}_${SLURM_ARRAY_JOB_ID:-0}_state.log"
exit ${STATUS}
