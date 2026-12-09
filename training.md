# Training the inverse model (C1) on Adroit

Every command, in order: set up Adroit once, render the synthetic dataset (32
generators x 300 objects), train, and bring the model back to run stage C on the scenes.

| Step | Where | Time |
|---|---|---|
| 1. Set up | Adroit login node | ~1 h, once |
| 2. Test render (2 tasks) | Adroit GPU | ~10 min + queue |
| 3. Full dataset (9600 objects) | Adroit GPUs (+ your RTX 5080) | ~3-5 h with 5-7 GPUs |
| 4. Train (150k steps) | one Adroit A100 | ~2-3 h (8 h limit) |
| 5. Use the model | your machine | ~15 min per scene |

Paths used below (change them if you like):

```bash
R=/scratch/network/$USER/real2proc        # data and logs (scratch: 195 GiB)
ENV=/scratch/network/$USER/envs/real2proc # conda env (home is only 9.3 GiB)
DATA=$R/synth/objects
```

## 1. Set up Adroit (once)

### Code

The cluster needs this working tree, including changes that are not committed yet.
Either commit and push them and clone on Adroit:

```bash
# on Adroit
cd /scratch/network/$USER
git clone --recurse-submodules https://github.com/gx5162/real2proc.git real2proc-code
```

or copy the working tree from your machine (no data, outputs or logs):

```bash
# on your machine, from the repo root
rsync -a --exclude /data --exclude /outputs --exclude /logs --exclude /slurm_logs \
    --exclude '__pycache__' ./ gx5162@adroit.princeton.edu:/scratch/network/gx5162/real2proc-code/
```

The submodules (`third_party/infinigen`, `third_party/dinov2`, `third_party/vggt`) must
be there either way. Below, the repo is at `/scratch/network/$USER/real2proc-code`; run
every command from its root:

```bash
cd /scratch/network/$USER/real2proc-code
```

### Conda env in scratch

Keep conda's and pip's caches out of home too:

```bash
module load anaconda3/2025.12
export CONDA_PKGS_DIRS=/scratch/network/$USER/conda_pkgs
export PIP_CACHE_DIR=/scratch/network/$USER/pip_cache
conda env create -p $ENV -f envs/real2proc.yml
conda activate $ENV

cd third_party/infinigen
INFINIGEN_MINIMAL_INSTALL=True pip install -e ".[sim]"
cd ../..

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,ml]"

python -c "import bpy, infinigen, real2proc, torch; print(bpy.app.version_string, torch.__version__)"
# expected: 4.2.0 ...
```

### DINOv2 weights

Training needs only DINOv2 (331 MB); compute nodes have no internet, so copy it:

```bash
# on your machine, from the repo root
ssh gx5162@adroit.princeton.edu mkdir -p /scratch/network/gx5162/real2proc-code/data/checkpoints
rsync -a data/checkpoints/dinov2 gx5162@adroit.princeton.edu:/scratch/network/gx5162/real2proc-code/data/checkpoints/
```

## 2. Test render (2 tasks)

Checks that Blender renders on Adroit's GPUs and measures the time per sample:

```bash
scripts/slurm/gen_data.sh $R/synth/test_run 2 cabinet chair -- -n 5
squeue -u $USER
```

When both tasks have ended:

```bash
grep -h "samples\|error\|Error" slurm_logs/r2p_datagen_*.out | tail
cat slurm_logs/r2p_datagen_*_state.log   # start and end time of each task
ls $R/synth/test_run/cabinet $R/synth/test_run/chair
```

Seconds per sample: `grep -h "sample " slurm_logs/r2p_datagen_*.out`. The first sample
on a node compiles the GPU kernels once (~5 min on an A100 slice); after that, expect
~6-8 s. The A100 slices (`3g.20gb`) are the least certain GPUs; to test one:

```bash
GPU_TYPE=3g.20gb scripts/slurm/gen_data.sh $R/synth/test_mig 1 box -- -n 5
```

If a GPU type fails, leave it out with `GPU_TYPE=nvidia_a100` (or `nvidia_a40`) below.

## 3. Full dataset: 32 generators x 300 objects

One command: 64 GPU tasks x 150 samples (2 per generator, each 135 train + 15 test; all
32 generators get 270 train + 30 test), then an index job that writes the list files.
~9 GB, ~480k files, ~5 h at best: the 2 h tasks run in the `gpu-short` QOS, at most
4 GPUs at once per user (`qos` prints the limits).

Each array task counts as one job against the QOS's per-user submit limit (100 in
`gpu-short`; 1 h jobs land in `gpu-test`, limit 10, which refused 320 tasks:
`QOSMaxSubmitJobPerUserLimit`). To see the limit:
`sacctmgr show qos format=Name%20,MaxSubmitPU,MaxJobsPU`. If 64 + 1 is still too many,
use 32 tasks x 300 (one per generator, ~40 min each):
`scripts/slurm/gen_data.sh $DATA 32 -- -n 300`. Finished test jobs don't count.

```bash
scripts/slurm/gen_data.sh $DATA
```

Watch it:

```bash
squeue -u $USER                                        # running / pending tasks
sacct -u $USER --starttime today --format=JobID,JobName,State,Elapsed | tail -20
cat slurm_logs/r2p_datagen_*_state.log | wc -l         # tasks finished
grep -l "Error\|Traceback" slurm_logs/r2p_datagen_*.out  # failed tasks
```

### Optional: render on your RTX 5080 at the same time

Every run needs its own seed; Adroit's task seeds are its job ids (7 digits, and
+1000000000 for the test split), so use small ones here. E.g. 4 processes, 30 cabinets each:

```bash
# on your machine, from the repo root
seq 1 4 | xargs -P 4 -I{} python scripts/gen_data.py cabinet --seed {} -n 30 --no-index -o data/synth/adroit_extra
# a test split too:
python scripts/gen_data.py cabinet --seed 5 -n 10 --split test --no-index -o data/synth/adroit_extra
# copy into the Adroit dataset (same layout, new seeds: nothing is overwritten)
rsync -a data/synth/adroit_extra/ gx5162@adroit.princeton.edu:/scratch/network/gx5162/real2proc/synth/objects/
```

Then rebuild the index on Adroit (it lists everything in `$DATA`):

```bash
module load anaconda3/2025.12 && conda activate $ENV
python scripts/gen_data.py --index-only -o $DATA
```

### Check the dataset

```bash
python scripts/gen_data.py --index-only -o $DATA   # prints train / test per generator
du -sh $DATA
```

Every generator should have ~270 train and ~30 test objects (a few fewer if samples
failed; failures are listed in the task logs). Missing tasks can be rerun by submitting
again into the same `$DATA`, e.g. `scripts/slurm/gen_data.sh $DATA 32` for one more
round of 30 per generator (train split).

## 4. Train

One A100, 150k steps (~2-3 h; ~20 passes over 230k views), 8 h limit:

```bash
mkdir -p $R/logs
sbatch --gres=gpu:nvidia_a100:1 scripts/slurm/train_inverse.sh $DATA $R/logs/c1_all \
    --steps 150000 --eval-every 10000
```

Watch it:

```bash
squeue -u $USER
tail -f slurm_logs/r2p_train_<jobid>.out   # loss every 100 steps, eval every 10k
```

Each line `{"step": ..., "loss": ..., "s": ...}` gives the speed (seconds since the
start). The eval lines give, per generator, the test `mae` next to `baseline_mae`
(another object's params): the model is learning where `mae` is clearly below the
baseline. If the test `mae` stops falling (or rises) long before 150k, the model is
overfitting: a shorter run (`--steps`) is as good.

The checkpoint `$R/logs/c1_all/last.pt` is written **only at the end**: a job stopped by
its time limit keeps nothing. If the speed is far below ~19 steps/s, cancel
(`scancel <jobid>`) and resubmit with fewer `--steps` or a longer `--time`:

```bash
sbatch --time=12:00:00 --gres=gpu:nvidia_a100:1 scripts/slurm/train_inverse.sh $DATA \
    $R/logs/c1_all --steps 150000 --eval-every 10000
```

## 5. Use the model

Copy the checkpoint back:

```bash
# on your machine, from the repo root
mkdir -p logs/c1_v2
rsync -a gx5162@adroit.princeton.edu:/scratch/network/gx5162/real2proc/logs/c1_all/ logs/c1_v2/
```

Point stage C at it: in `configs/inverse.yaml`, set

```yaml
checkpoint: logs/c1_v2/last.pt
```

and rerun the scenes from stage C (inverse, placement, assembly; stage B is kept):

```bash
python scripts/run_pipeline.py -o outputs/scenes/IMG_5254 --from inverse --force
python scripts/run_pipeline.py -o outputs/scenes/IMG_5250 --from inverse --force
```

Stage C on one scene takes ~5 min (with asset export), placement and assembly ~2 min.
