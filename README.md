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

# tests (~12 min; build, export, encoding, data generation and MuJoCo checks)
python -m pytest tests -q
```

### Generators

32 generators, each with a parameter schema in `src/real2proc/procgen/schemas/`:

- **Articulated (18):** Infinigen's sim objects (`infinigen/assets/sim_objects/`):
  box, cabinet, dishwasher, door, door_handle, drawer, faucet, lamp, microwave, oven,
  pepper_grinder, plier, refrigerator, soap_dispenser, stovetop, toaster, trash, window.
- **Static (14):** Infinigen's indoor furniture factories (`autoschema.STATIC_GENERATORS`):
  bed (frame and mattress, no bedding), sofa, armchair, chair, office_chair,
  dining_table, coffee_table, side_table, desk, sidetable_desk, bookcase, large_shelf,
  cell_shelf, tv_stand. They have no joints and export as one rigid link fixed to the
  world (URDF or MJCF; no USD), with baked textures and convex collision pieces.

Regenerate schemas after changing the Infinigen submodule (draw sites are file
positions): `python scripts/gen_schemas.py` (all), or `-n bed sofa` for some.

### Training data for the inverse model

Data is written in DI-PCG's dataset layout: per generator, one folder per object
(`params.txt`, `sample.json` with encoded params and cameras, 24 RGBA + depth PNGs) and
`train_list_mv.txt` / `test_list_mv.txt`.

```bash
# locally: 100 train + 10 test cabinets; each run also rebuilds the list files
python scripts/gen_data.py cabinet --seed 1 -n 100
python scripts/gen_data.py cabinet --seed 2 -n 10 --split test

# Slurm, one command: all 32 generators x 300 samples (64 GPU tasks x 150, 10% test),
# then the index; every step of a cluster run is in training.md
scripts/slurm/gen_data.sh /scratch/network/$USER/real2proc/synth/objects
```

The Slurm scripts (`scripts/slurm/`) are set up for Princeton's Adroit: conda from
`module load anaconda3/2025.12`, the env in `/scratch/network/$USER/envs/real2proc`
(home is too small for it; create it there with `conda env create -p ...`), data and
logs in scratch. `CONDA_MODULE`, `CONDA_ENV`, `GPU_TYPE` and `ACCOUNT` change that;
see the header of each script. Copy `data/checkpoints/` to the cluster (compute nodes
need no internet).

About 0.9 MB per sample at 256 px. See `src/real2proc/synth/objects/datagen.py` for the
layout and randomization.

### Inverse model (C1)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,ml]"

# shared DiT over several generators; needs the DINOv2 weights (see Model checkpoints)
python scripts/train_inverse.py data/synth/objects --generators box cabinet door \
    --steps 6000 --ema-decay 0.999 --out logs/c1_small

# Slurm: one GPU job (the checkpoint is saved at the end: give --time room for --steps)
sbatch scripts/slurm/train_inverse.sh /scratch/network/$USER/real2proc/synth/objects \
    /scratch/network/$USER/real2proc/logs/c1_all --steps 150000
```

The model is DI-PCG's DiT with marked real2proc edits (one model for all generators,
masked loss); see `src/real2proc/inverse/dipcg/NOTICE.md`.

Training reports its val score (half of the rendered test objects, by object); the
other half is for the final evaluation, DI-PCG's shape metrics (Chamfer distance, EMD,
F-Score) between the predicted and the true asset, plus the param error, for any number
of checkpoints on the same objects and views:

```bash
python scripts/eval_inverse.py all --data data/synth/objects -o outputs/eval/c1 \
    --ckpt c1=logs/c1_all/last.pt          # -> outputs/eval/c1/summary.md

# Slurm: predict (GPU), metrics (one CPU task per generator), summary; see training.md
scripts/slurm/eval_inverse.sh OUT DATA --ckpt c1=.../last.pt
```

### Architecture ablation

`scripts/train_ablation.py` trains three models that predict the params from one
image, each under the same protocol, to see what the diffusion model is worth
(`src/real2proc/inverse/ablation.py`):

| Model | Encoder | Head |
|---|---|---|
| ViT + MLP | DINOv2 ViT-B/14, pretrained, fine-tuned | MLP, one output layer per generator |
| CNN + MLP | ResNet-50, pretrained, fine-tuned | the same MLP |
| DI-PCG | DINOv2 ViT-B/14, frozen | DiT (diffusion), as in `scripts/train_inverse.py` |

```bash
D=data/synth/objects
python scripts/train_ablation.py $D --encoder vit --out logs/abl_vit_mlp
python scripts/train_ablation.py $D --encoder cnn --lr 3e-4 --encoder-lr 1e-4 --out logs/abl_cnn_mlp
python scripts/train_ablation.py $D --head diffusion --weight-decay 0 --warmup 500 \
    --schedule constant --grad-clip 0 --out logs/abl_dipcg

# Slurm: one GPU job of up to 4 h; submit the same line again to continue a longer run
sbatch scripts/slurm/train_ablation.sh /scratch/network/$USER/real2proc/synth/objects \
    /scratch/network/$USER/real2proc/logs/abl_vit_mlp --encoder vit
```

Fixed for every model: the first 300 training objects of each generator with all
their views (`--objects`), 224 x 224 images on a white background with the DINOv2
(= ImageNet) normalization, 150,000 steps at batch size 32 (`--steps`,
`--batch-size`), AdamW, and the seed (`--seed`). For one seed every model is given
the same batches in the same order, also when a run is cut into several jobs
(`--hours`, `--resume`), and is scored on the same views of the held-out objects (the
whole rendered test split: the protocol fixes every setting, so nothing is chosen on
it). The models differ in architecture and in the optimizer's learning rates, weight
decay and schedule. The DI-PCG model predicts the clean params (`--epsilon` for
DI-PCG's own noise prediction) and is scored on the mean of four samples.

The score is a per-parameter *skill* (`src/real2proc/inverse/evaluate.py`): 1 for a
parameter the model gets right and 0 for one it predicts no better than the training
objects' median or most common value. `<out>/eval.json` has it for every parameter,
and the printed table has, per generator, the mean skill and how many parameters are
above 0.3 and below 0.05. `--eval-only` scores a finished run again. The CNN model
needs the ResNet-50 weights (see Model checkpoints).

### Scene evaluation on ARKitScenes

The whole pipeline on ARKitScenes videos (Apple; 3D boxes of the furniture and the
camera path as ground truth), scored for scale and gravity error, and per furniture
class for detection (recall, precision at 3D IoU 0.25 / 0.5) and placement (IoU,
centre, size, yaw errors). Download and every command: training.md, section 7.

```bash
python scripts/prepare_arkitscenes.py data/arkitscenes/raw -o data/arkitscenes/scenes
python scripts/run_pipeline.py data/arkitscenes/scenes/47331651/video.mp4 -o outputs/scenes/arkit_47331651
python scripts/eval_arkitscenes.py outputs/scenes/arkit_* -o outputs/eval/arkitscenes
scripts/slurm/arkitscenes.sh RAW WORK CHECKPOINT      # Slurm: one GPU task per video
```

### Model checkpoints

Downloaded weights go under `data/checkpoints/`. `/data/` and `*.pt` are git-ignored,
so checkpoints are never committed.

| Model | Used by | How it is obtained | Location |
|---|---|---|---|
| VGGT-1B | geometry (A) | manual download | `data/checkpoints/vggt/model.pt` |
| SAM 3 | instances (B) | manual download, gated | `data/checkpoints/sam3/` |
| DINOv2 ViT-B/14 | inverse model (C1) | manual download | `data/checkpoints/dinov2/dinov2_vitb14_pretrain.pth` |
| ResNet-50 | ablation only (CNN + MLP) | manual download | `data/checkpoints/resnet50/resnet50-11ad3fa6.pth` |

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

**ResNet-50** (100 MB, torchvision's ImageNet weights, BSD 3-Clause), only for the
CNN model of the architecture ablation:

```bash
mkdir -p data/checkpoints/resnet50
wget -P data/checkpoints/resnet50 https://download.pytorch.org/models/resnet50-11ad3fa6.pth
```

**SAM 3** (3.4 GB) is gated: request access once on
[facebook/sam3](https://huggingface.co/facebook/sam3), then log in with a read token
from https://huggingface.co/settings/tokens and download it:

```bash
hf auth login
hf download facebook/sam3 --local-dir data/checkpoints/sam3
```

**Clusters.** All of these load from `data/checkpoints/`, so compute nodes need no
internet access and no Hugging Face login. Copy the folder there, or pass another
location (`--checkpoint`, `--dino-checkpoint`, `model:` in `configs/instances.yaml`).

### Filming

The pipeline expects a phone video of one room, filmed like this:

- **Landscape.** Either way round is fine (the video's rotation tag is applied). VGGT
  keeps only the middle square of a portrait frame, which cuts off most of the floor
  and ceiling; stage A warns on portrait video.
- **Floor in view.** Tilt the camera a little down so the floor shows in most frames:
  gravity and the room's floor come from it. Catch
  the ceiling now and then too; without it the room height is a guess (2.6 m).
- **Every wall.** Walk along the walls or turn a full circle. A wall never seen is
  closed just past the furthest thing seen, so the room comes out too small.
- **Steady.** Hold the phone at chest height (measure it and pass `--camera-height`
  for an exact scale), move slowly with no quick turns (motion blur), and keep 1x: no zooming, which
  switches lenses.
- **20-60 s.** Stage A uses 48 keyframes evenly spaced in time; neighbouring keyframes
  must overlap, so long videos reconstruct worse, and stage B takes longer.
- **Whole objects.** Show each object fully at least once and from a few angles.
  Doors and fridges are scale cues (used only without metric depth) only if their
  bottom edge, at the floor, is in view.
- **Lights on, nobody moving** in the room.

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
are in VGGT's arbitrary units until `run_scale.py` (below) sets the scale.

### Instances (B): objects from video with SAM 3

Needs stage A's output for the same video and the SAM 3 checkpoint:

```bash
pip install -e ".[instances]"

python scripts/run_instances.py outputs/scenes/kitchen --video video.mp4
```

Objects are found in 3D from SAM 3's 2D masks, with no tracking. SAM 3 detects the
text prompts in `configs/instances.yaml` (one or more per Infinigen generator, plus
look-alikes to ignore) in each keyframe on its own. Two masks are one object when the
other views that see both of them put them in one mask (a majority for masks of the
same type, nearly all for different types: `graph` in the config). Each object's type
is voted over its masks, and an object voted a look-alike is dropped. Then every
voxel of the fused scene goes to the object whose masks cover it in most of the views
that see it (the smallest mask, when nested: a box on a dresser; `lift` in the
config). An object is the points of its voxels; one left with none (every view puts
them in other objects) is dropped. Crops come from the keyframes where most of the
object is visible (not hidden, not out of view) and its mask agrees with its 3D
points. With `complete: true`, a crop shows the whole object: the parts hidden behind
something or past the image edge are painted from its 3D points, and the photo is kept
where the object is seen (`instances/complete.py`). The scene directory gets `instances.json`, `masks.npz` (keyframe masks aligned
with `geometry.npz`; format in `src/real2proc/io/instances.py`), RGBA crops in
`crops/<id>/` and object point clouds in `points/<id>.ply`. `instances.json` also
lists every SAM 3 detection, its prompt and the object it went into (or why none).

This takes about a minute and 2 GB of GPU memory. SAM 3's raw detections are kept in
`sam3_keyframes.npz`; `--force --reuse-detections` redoes only the 3D part (seconds),
to try other `aggregate` settings. The process holds at most 60% of the GPU and stops
if free RAM falls below 4 GB.

### Scale and gravity

After stage B:

```bash
python scripts/run_scale.py outputs/scenes/kitchen --ply
python scripts/run_scale.py outputs/scenes/kitchen --known door=2.10 --force  # measured
python scripts/run_scale.py outputs/scenes/kitchen --camera-height 1.45 --force
```

Gravity comes from the floor plane (else the walls, else the camera orientation). The
scale, in metres per VGGT unit, comes from the best kind of guess there is:

1. **Measured:** a height you measured, `--known <generator or object id>=<metres>`, or
   the height you held the phone at, `--camera-height <metres>`.
2. **Metric depth:** [MoGe-2](https://github.com/microsoft/MoGe) predicts depth in
   metres on each keyframe, given VGGT's focal length. The median over pixels of its
   depth over VGGT's is one guess per keyframe; the median over keyframes is the
   scene's (`metric_depth` in `configs/scale.yaml`; about 1 min on the GPU). On three
   ARKitScenes scans it was within 1-6% of the true scale.
3. **Priors:** the heights of doors and fridges of standard size from stage B.

Within a kind, guesses are combined by a weighted median. `--scale` sets the scale
outright. MoGe-2 is installed without its dependencies, which would upgrade numpy past
what bpy 4.2 supports:

```bash
pip install --no-deps git+https://github.com/microsoft/MoGe.git \
    git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37
```

Its weights (`microsoft/moge-2-vitl-normal`, downloaded on first use) are CC BY-NC-SA
4.0: non-commercial use only. This fills
`scale` and `gravity` in `geometry.npz`; cameras, depth and stage B's outputs stay in
model units. Every guess and the planes found go to `scale.json`. The script warns
when walls lean under the estimated gravity (a warped reconstruction) or when the
guesses disagree. `--ply` writes `points_upright.ply`: metres, +z up, floor at z = 0.

### Room

After `run_scale.py` (and stage B, whose objects are masked out):

```bash
python scripts/run_room.py outputs/scenes/kitchen --ply
```

The room is a box, in metres with +z up and the floor at z = 0. Its walls are planes
fitted to the scan with every object removed, snapped to a rectangle; on each side the
outermost wall wins (inner planes are furniture). A side the video never saw is closed
just past everything seen and the cameras. A corner of the box the scan found empty
(nothing seen, no camera passing within reach: an L-shaped room, a hallway off one
side) is cut out when it is at least 1 m each way, so the room is one polygon with
square corners; the cut's walls are guesses like an unseen side. The ceiling is the scan's, else 2.6 m. The
room type (Infinigen's: `kitchen` if a fridge, oven etc. was found, else
`living-room`) picks the materials. Every object found as a door or window goes in its
closest wall, seen or not, where it is along that wall; no wall moves. The opening is
as wide and tall as the object's points (2nd to 98th percentile along the wall and in
height), and a door starts at the floor. Cabinet doors are merged into their cabinets in stage
B. The wall, floor and ceiling materials are the Infinigen (class, seed) that
look most like crops of those surfaces in the keyframes: the class by DINOv2 features
(smooth plaster, tiles, wood), then its seed by colour. They are matched against a
library of Infinigen renders that is built in `data/room_materials/` on first use
(about 2 minutes); a surface the video shows too little of keeps Infinigen's random
pick. `--no-materials` skips this. Writes `room.json` (format in
`src/real2proc/io/room.py`), which assembly turns into an Infinigen floor plan
(`PredefinedFloorPlanSolver`). `--ply` writes `room.ply`, the room's inside, to open
with `points_upright.ply`. Settings in `configs/room.yaml`.

### Inverse (C) on a scene

After stage B, with a trained C1 checkpoint (`checkpoint:` in `configs/inverse.yaml`):

```bash
python scripts/run_inverse.py outputs/scenes/kitchen --export
```

Every object's crops go through the model (8 samples per crop by default); the
prediction is the sample closest to all the others. Objects of generators the model was
not trained on are skipped and listed. Writes `params.json` (generator, params and seed
per object; format in `src/real2proc/io/programs.py`). `--export` builds each predicted
asset in Blender and exports it to `assets/<id>/` (URDF by default).

### Placement (D)

After `run_scale.py` and `run_inverse.py --export`:

```bash
python scripts/run_placement.py outputs/scenes/kitchen --ply
```

Per object, in metres with +z up and the floor at z = 0: an upright box around its
points gives a first yaw, position and size; the exported asset's mesh (URDF, every
joint closed) is then fitted to the points by ICP from four quarter turns, solving for
yaw and position. The size is one scale for all three axes, the measured height (floor
or lowest seen point to the top) over the asset's, within 0.5-2x, so the asset keeps
its proportions. It is not fitted: only the seen points pull on the asset, so surface
without points costs nothing and a fitted size only grows; a stretch per axis also
distorts handles and legs (`icp.fit_scale`: `uniform`, `none` or `axes`).
What each object stands on (`placement/support.py`, `support:` in the config):
furniture is fitted first and always stands on the floor, its height measured from the
floor to its top (scans rarely see the bottom of anything). Small items (boxes, lamps,
bins, microwaves...) come next, lowest first: each stands on the top of the furniture
or box under it whose height is closest to its lowest seen point (from 0.3 m below to
0.15 m above), else on the floor, and slides until all of it is on that top; boxes
stack. A small item's bottom reaches down at most 0.3 m; further, it keeps its own
height.

With `room.json`, every asset is then kept inside the walls (`placement/walls.py`,
`room:` in the config). A wall the video never saw only closes the room past what was
seen, so if an object's own points lie past it, that wall moves out (`room.json` is
updated); seen walls never move. Yaws within 10° of the room's axes are squared to
them. An asset sticking out past a wall slides straight back in, keeping its turn and
size; one longer than the room is flagged and left. Wall furniture (shelves, cabinets,
desks, beds...) within 0.3 m of a seen wall and square to it slides back against it,
since scans often see only its front. Doors and windows in openings are left to
assembly. Objects overlapping each other are not handled. Writes
`placements.json` (a 4x4 per object plus fit quality; format in
`src/real2proc/io/placements.py`); few inliers mean stage C got the shape or size
wrong, and `AMBIGUOUS` means another turn fits almost as well. `--ply`
writes `placed.ply`, the placed assets, to open in MeshLab with `points_upright.ply`
(`run_scale.py --ply`). Settings in `configs/placement.yaml`.

### Assembly (E)

After placement:

```bash
python scripts/run_assembly.py outputs/scenes/kitchen
```

Writes, in metres with +z up and the floor at z = 0:

- `scene.json`: the scene program. Per object its generator, seed, params, pose and
  stretch, and how sure each stage was (format in `src/real2proc/io/scene.py`).
- `sim/<id>/`: each object's URDF with stage D's stretch built in (meshes, joints,
  prismatic limits and inertials stretched exactly). Its pose is in `scene.json`.
- `scene.glb`: the textured meshes and the room (inward-facing, so see-through from
  outside), for any viewer.
- `scene.blend`: every asset rebuilt live by Infinigen from its params, editable,
  named `obj_<id>_<generator>`, joints closed, inside Infinigen's walls, floor,
  ceiling and skirting boards for `room.json`, with the materials `room.json` picked.
  The walls are solid (0.2 m, their outside in the wall's material); the ceiling and
  roof are hidden in the viewport (they still render). Doors and windows are
  cut through the walls (and the skirting) and filled with the stage C asset of that
  object, stretched to the opening, instead of its stage D placement; one in no wall
  is left out.
- `sim/room.urdf`: the room as static slabs, with holes for the doors and windows.

Without `room.json` (no `run_room.py`) there is a plain floor instead of the room.

`--formats glb` skips the (slower) `.blend`. Settings in `configs/assembly.yaml`.

### Whole pipeline

```bash
python scripts/run_pipeline.py kitchen.mp4 -o outputs/scenes/kitchen --known door=2.03
python scripts/run_pipeline.py -o outputs/scenes/kitchen --from placement --force
```

Runs geometry, instances, scale, room, inverse (with `--export`), placement and
assembly in order, skipping stages whose output exists. `--from` / `--to` choose a range, `--force`
reruns it, and `--known` / `--scale` / `--camera-height` go to `run_scale.py`.
