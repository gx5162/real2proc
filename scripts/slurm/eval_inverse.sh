#!/bin/bash
# Evaluate stage C checkpoints (scripts/eval_inverse.py) on Slurm, one command.
#
# usage (from the repo root, on the login node; see training.md):
#   scripts/slurm/eval_inverse.sh OUT DATA --ckpt NAME=PATH [--ckpt NAME=PATH ...] [ARGS]
#   scripts/slurm/eval_inverse.sh $R/eval/c1 $R/synth/objects --ckpt c1=$R/logs/c1_all/last.pt
# -> OUT/summary.md: CD / EMD / F-Score / param MAE per model, overall and per generator.
# ARGS go to eval_inverse.py predict (--split val|test, --views, --samples, --generators,
# --max-objects ...).
#
# Run directly, the script submits three jobs:
#   1. predict  (1 GPU, PREDICT_TIME, default 59 min: Adroit's gpu-test QOS, which
#      starts quickly). ~10 min per checkpoint for the default test split (32 x 15
#      objects x 2 views); with many checkpoints, raise PREDICT_TIME.
#   2. metrics  (CPU array, one task per generator, after 1 succeeded): builds the true
#      and predicted assets in Blender and scores them. No GPU, so it doesn't wait for
#      one or count against the per-user GPU limit. ~3-5 min per checkpoint per task.
#   3. summary  (after every metrics task has ended, also failed ones): the tables.
# If a step failed, rerun it alone, e.g. a metrics task (from the repo root, env active):
#   python scripts/eval_inverse.py metrics -o OUT --generator chair
#   python scripts/eval_inverse.py summary -o OUT
#
# Environment (same as gen_data.sh): CONDA_MODULE (default anaconda3/2025.12),
# CONDA_ENV (default /scratch/network/$USER/envs/real2proc), ACCOUNT (optional).
# DATA must hold the rendered test split (gen_data.sh makes one); the DINOv2 weights
# load from data/checkpoints/dinov2.
set -euo pipefail

[ $# -ge 3 ] || { sed -n '4,9p' "$0" >&2; exit 2; }
OUT="$1"; DATA="$2"; shift 2
CONDA_MODULE="${CONDA_MODULE-anaconda3/2025.12}"
CONDA_ENV="${CONDA_ENV:-/scratch/network/${USER}/envs/real2proc}"
ACCOUNT_ARGS=(); [ -n "${ACCOUNT:-}" ] && ACCOUNT_ARGS=(--account="${ACCOUNT}")
ACTIVATE="CONDA_MODULE='${CONDA_MODULE}' CONDA_ENV='${CONDA_ENV}'
[ -n \"\${CONDA_MODULE}\" ] && module load \"\${CONDA_MODULE}\"
eval \"\$(conda shell.bash hook)\"
conda activate \"\${CONDA_ENV}\""

# array size: the generators named with --generators, else every generator with a
# schema (tasks past the evaluated generators exit at once)
NUM_GENERATORS=0
in_list=0
for a in "$@"; do
    if [ "${a}" = "--generators" ]; then in_list=1; continue; fi
    [[ "${a}" == --* ]] && in_list=0
    [ "${in_list}" -eq 1 ] && NUM_GENERATORS=$((NUM_GENERATORS + 1))
done
if [ "${NUM_GENERATORS}" -eq 0 ]; then
    NUM_GENERATORS=$(ls src/real2proc/procgen/schemas/*.json | wc -l)
fi

mkdir -p slurm_logs "${OUT}"
ARGS=$(printf ' %q' "$@")
PREDICT=$(sbatch --parsable "${ACCOUNT_ARGS[@]}" --job-name=r2p_eval_predict \
    --gres=gpu:1 --time="${PREDICT_TIME:-00:59:00}" --cpus-per-task=4 --mem=32G \
    --output=slurm_logs/%x_%j.out \
    --wrap="${ACTIVATE}
python scripts/eval_inverse.py predict --data '${DATA}' -o '${OUT}'${ARGS}")
PREDICT="${PREDICT%%;*}"
METRICS=$(sbatch --parsable "${ACCOUNT_ARGS[@]}" --job-name=r2p_eval_metrics \
    --dependency="afterok:${PREDICT}" --array="0-$((NUM_GENERATORS - 1))" \
    --time="${METRICS_TIME:-02:00:00}" --cpus-per-task=2 --mem=8G \
    --output=slurm_logs/%x_%A_%a.out \
    --wrap="${ACTIVATE}
python scripts/eval_inverse.py metrics -o '${OUT}' --index \${SLURM_ARRAY_TASK_ID}")
METRICS="${METRICS%%;*}"
SUMMARY=$(sbatch --parsable "${ACCOUNT_ARGS[@]}" --job-name=r2p_eval_summary \
    --dependency="afterany:${METRICS}" --time=00:15:00 --cpus-per-task=1 --mem=4G \
    --output=slurm_logs/%x_%j.out \
    --wrap="${ACTIVATE}
python scripts/eval_inverse.py summary -o '${OUT}'")
echo "predict ${PREDICT}, metrics ${METRICS} (${NUM_GENERATORS} tasks), summary ${SUMMARY%%;*} -> ${OUT}/summary.md"
