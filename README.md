# Real2Proc

Real-to-procedural indoor scene recovery: turn an RGB video of an indoor scene into an
editable scene of articulated Infinigen procedural assets. See
[project_plan.md](project_plan.md) for the full design.

## Installation

Requires Linux, conda, and Python 3.11 (Infinigen pins `python==3.11.*` and `bpy==4.2.0`).

### 1. Clone with submodules

```bash
git clone --recurse-submodules <repo-url> real2proc
cd real2proc
```

If you already cloned without submodules:

```bash
git submodule update --init
```

Infinigen is vendored as a submodule at `third_party/infinigen`, pinned to release `1.26.0`.

### 2. Create the conda environment

```bash
conda env create -f envs/real2proc.yml
conda activate real2proc
```

### 3. Install Infinigen

Minimal install (no C++ terrain / OpenGL ground-truth builds) plus the `sim` extra, which
provides the articulated-asset exporters (MJCF / URDF / USD):

```bash
cd third_party/infinigen
INFINIGEN_MINIMAL_INSTALL=True pip install -e ".[sim]"
cd ../..
```

### 4. Install Real2Proc

```bash
pip install -e ".[dev]"
```

This also pins `trimesh==3.22.5` (the version in Infinigen's lockfile). Newer trimesh
breaks Infinigen's URDF exporter. `pip check` may report `bpy 4.2.0 is not supported on
this platform`; this is a false positive and can be ignored.

### 5. Verify

```bash
python -c "import bpy, infinigen, real2proc; print(bpy.app.version_string)"
# expected: 4.2.0

# build one articulated cabinet from sampled params and export it as URDF (~5 s)
python scripts/export_asset.py -n cabinet --sample-seed 3 -f urdf -o outputs/sim/cabinet_3

# tests (~7 min; build, export, encoding, data generation and MuJoCo checks)
python -m pytest tests -q
```

### Training data for the inverse model

Data is written in DI-PCG's dataset layout: per generator, one folder per object
(`params.txt`, `sample.json` with encoded params and cameras, 24 RGBA + depth PNGs) and
`train_list_mv.txt` / `test_list_mv.txt`.

```bash
# locally: 100 train + 10 test cabinets; each run also rebuilds the list files
python scripts/gen_data.py cabinet --seed 1 -n 100
python scripts/gen_data.py cabinet --seed 2 -n 10 --split test

# Slurm, one command: 1000 GPU tasks x 100 samples over 4 generators (10% test), then the index
scripts/slurm/gen_data.sh /n/fs/<share>/real2proc/data/synth/objects 1000 \
    cabinet drawer door refrigerator -- -n 100
```

About 0.9 MB per sample at 256 px. See `src/real2proc/synth/objects/datagen.py` for the
layout and randomization.

### Inverse model (C1)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,ml]"

# shared DiT over several generators; needs the DINOv2 weights (see Model checkpoints)
python scripts/train_inverse.py data/synth/objects --generators box cabinet door \
    --steps 6000 --ema-decay 0.999 --out logs/c1_small
```

The model is DI-PCG's DiT with marked real2proc edits (one model for all generators,
masked loss); see `src/real2proc/inverse/dipcg/NOTICE.md`.

### Model checkpoints

Downloaded weights go under `data/checkpoints/`. `/data/` and `*.pt` are git-ignored,
so checkpoints are never committed.

| Model | Used by | How it is obtained | Location |
|---|---|---|---|
| VGGT-1B | geometry (A) | manual download | `data/checkpoints/vggt/model.pt` |
| SAM 3 | instances (B) | automatic on first use, gated | Hugging Face cache (`$HF_HOME`) |
| DINOv2 ViT-B/14 | inverse model (C1) | manual download | `data/checkpoints/dinov2/dinov2_vitb14_pretrain.pth` |

**VGGT-1B** (5 GB, no access request needed; CC-BY-NC-4.0, non-commercial):

```bash
pip install -U huggingface_hub
hf download facebook/VGGT-1B model.pt --local-dir data/checkpoints/vggt
```

**DINOv2 ViT-B/14** (330 MB, Apache 2.0). Its code is the pinned submodule
`third_party/dinov2`, so it loads with no network access:

```bash
mkdir -p data/checkpoints/dinov2
wget -P data/checkpoints/dinov2 https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
```

**SAM 3** is gated: request access once on [facebook/sam3](https://huggingface.co/facebook/sam3),
then log in with `hf auth login` (paste a read token from
https://huggingface.co/settings/tokens). `transformers` fetches it the first time
`facebook/sam3` is loaded. To fetch it in advance, for example before running on cluster
nodes without internet:

```bash
hf download facebook/sam3
```

**Clusters.** VGGT and DINOv2 load from `data/checkpoints/`, so compute nodes need no
internet. SAM 3 goes to the Hugging Face cache (`~/.cache` by default): point it at
shared storage and fill it once on a node with internet:

```bash
export HF_HOME=/n/fs/<share>/cache/huggingface
hf download facebook/sam3
```

### Geometry (A): cameras and depth from video

VGGT is vendored as a submodule at `third_party/vggt` (cloned by step 1). With torch
installed (see "Inverse model" above) and the VGGT-1B checkpoint downloaded:

```bash
pip install -e third_party/vggt

python scripts/run_geometry.py video.mp4 -o outputs/scenes/kitchen --ply
```

This picks 48 evenly spaced keyframes and writes `frames/<id>.png` (at the model's
resolution, 518 px wide), `geometry.npz` (cameras, depth, confidence; format and
conventions in `src/real2proc/io/geometry.py`) and `points.ply` (fused point cloud, for
checking in MeshLab). Defaults are in `configs/geometry.yaml`. Depth and translations
are in VGGT's arbitrary units; metric scale and gravity are not estimated yet.

### Not yet covered

SAM 3 (instances) is not integrated yet; its install steps will be added with that
module.
