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

# tests (~2.5 min; build, export and MuJoCo checks)
python -m pytest tests -q
```

### Not yet covered

The learned components (VGGT-Ω, SAM 2, DINO, PyTorch) are not installed yet; this
section will be extended when those modules are added.
