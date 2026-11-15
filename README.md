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

# shared DiT over several generators; DINOv2 is downloaded via torch.hub on first use
python scripts/train_inverse.py data/synth/objects --generators box cabinet door \
    --steps 6000 --ema-decay 0.999 --out logs/c1_small
```

The model is DI-PCG's DiT with marked real2proc edits (one model for all generators,
masked loss); see `src/real2proc/inverse/dipcg/NOTICE.md`.

### Not yet covered

VGGT-Ω and SAM 3 are not installed yet; this section will be extended when those
modules are added.
