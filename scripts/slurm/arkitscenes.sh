#!/bin/bash
# Run the whole pipeline on ARKitScenes videos and evaluate it (scripts/prepare_arkitscenes.py,
# run_pipeline.py, eval_arkitscenes.py) on Slurm, one command.
#
# usage (from the repo root, on the login node; see training.md):
#   scripts/slurm/arkitscenes.sh RAW WORK CHECKPOINT [VIDEO_ID ...]
#   scripts/slurm/arkitscenes.sh $R/arkitscenes/raw $R/arkitscenes $R/logs/c1_all/last.pt
# RAW: download_data.py's raw folder (assets mov annotation lowres_wide.traj, and
# metadata.csv); default VIDEO_IDs: every video folder in RAW. Writes
#   WORK/prepared/<id>/      video.mp4 (upright, 30 fps, 1280 px), gt.json, traj.txt
#   WORK/scenes/arkit_<id>/  the pipeline output (stage C uses CHECKPOINT)
#   WORK/eval/summary.md     the metrics over all scenes (scenes/<scene>.json per scene)
#
# Run directly, the script submits an array (one GPU task per video: prepare, pipeline,
# evaluate) and a summary job after it. A task skips steps whose output exists, so a
# resubmission continues where a task stopped; to redo a scene, delete its folders.
# Budget per video (2-5 min long): prepare ~2 min, pipeline ~20-30 min on an A100.
# Needs, besides the training setup: pip install -e ".[instances]" and -e third_party/vggt
# in the env, and the VGGT and SAM 3 checkpoints in data/checkpoints (training.md).
#
# Environment (same as gen_data.sh): CONDA_MODULE, CONDA_ENV, GPU_TYPE, ACCOUNT.
# NUM_KEYFRAMES (optional): stage A keyframes (configs/geometry.yaml otherwise). VGGT's
# memory grows with it: about 21 GB at 100 and 41 GB at 200, so past ~100 ask for an
# 80 GB GPU, and for more time (SAM 3 and MoGe run per keyframe).
#SBATCH --job-name=r2p_arkit
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail

[ $# -ge 3 ] || { sed -n '5,12p' "$0" >&2; exit 2; }
RAW="$1"; WORK="$2"; CKPT="$3"; shift 3
IDS=("$@")
if [ ${#IDS[@]} -eq 0 ]; then
    for d in "${RAW}"/Validation/* "${RAW}"/Training/*; do [ -d "$d" ] && IDS+=("$(basename "$d")"); done
fi
[ ${#IDS[@]} -gt 0 ] || { echo "no videos under ${RAW}/{Validation,Training}" >&2; exit 2; }
CONDA_MODULE="${CONDA_MODULE-anaconda3/2025.12}"
CONDA_ENV="${CONDA_ENV:-/scratch/network/${USER}/envs/real2proc}"
ACCOUNT_ARGS=(); [ -n "${ACCOUNT:-}" ] && ACCOUNT_ARGS=(--account="${ACCOUNT}")
GRES="gpu:${GPU_TYPE:+${GPU_TYPE}:}1"
activate() {
    [ -n "${CONDA_MODULE}" ] && module load "${CONDA_MODULE}"
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV}"
}

# ---- run directly: submit the array (this script) and the summary job
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    [ -f "${CKPT}" ] || { echo "no checkpoint at ${CKPT}" >&2; exit 2; }
    mkdir -p slurm_logs "${WORK}"
    ARRAY=$(sbatch --parsable --array="0-$((${#IDS[@]} - 1))" --export=ALL --gres="${GRES}" \
        "${ACCOUNT_ARGS[@]}" "$0" "${RAW}" "${WORK}" "${CKPT}" "${IDS[@]}")
    ARRAY="${ARRAY%%;*}"
    SUMMARY=$(sbatch --parsable --dependency="afterany:${ARRAY}" --job-name=r2p_arkit_summary \
        "${ACCOUNT_ARGS[@]}" --time=00:15:00 --cpus-per-task=1 --mem=4G \
        --output=slurm_logs/%x_%j.out --export=ALL \
        --wrap="CONDA_MODULE='${CONDA_MODULE}' CONDA_ENV='${CONDA_ENV}'; $(declare -f activate); activate && python scripts/eval_arkitscenes.py --summary-only -o '${WORK}/eval'")
    echo "array ${ARRAY} (${#IDS[@]} videos: ${IDS[*]}), summary ${SUMMARY%%;*} -> ${WORK}/eval/summary.md"
    exit 0
fi

# ---- array task: one video
VID="${IDS[${SLURM_ARRAY_TASK_ID}]}"
SCENE="${WORK}/scenes/arkit_${VID}"
activate
echo "host $(hostname)  task ${SLURM_ARRAY_TASK_ID}  video ${VID}  gpus ${CUDA_VISIBLE_DEVICES:-?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

python scripts/prepare_arkitscenes.py "${RAW}" -o "${WORK}/prepared" --video-id "${VID}"
KF_ARGS=(); [ -n "${NUM_KEYFRAMES:-}" ] && KF_ARGS=(--num-keyframes "${NUM_KEYFRAMES}")
python scripts/run_pipeline.py "${WORK}/prepared/${VID}/video.mp4" -o "${SCENE}" --to room "${KF_ARGS[@]}"
[ -f "${SCENE}/params.json" ] || python scripts/run_inverse.py "${SCENE}" --export --checkpoint "${CKPT}"
python scripts/run_pipeline.py -o "${SCENE}" --from placement
python scripts/eval_arkitscenes.py "${SCENE}" --gt "${WORK}/prepared" -o "${WORK}/eval" --no-summary
