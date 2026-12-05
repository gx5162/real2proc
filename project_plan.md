# Real2Proc: Real-to-Procedural Indoor Scene Recovery

**Goal.** Turn an RGB video of an indoor scene into an editable 3D scene composed of
separable, articulated procedural assets, by recovering the Infinigen generator type,
generator parameters, and 6-DoF placement of every object in the scene.

**Why this matters.** Feed-forward reconstruction gives you one fused mesh with no
semantics, no part structure, and no joints. Procedural recovery gives you a scene
*program*: every object is a separate asset with interpretable parameters, clean
topology, PBR materials, and (for cabinets, drawers, doors, appliances) a kinematic
tree exportable to URDF / USD / MJCF. That makes the output directly usable for
simulation, robotics, and editing rather than only for viewing.

---

## 1. System overview

```
RGB video
   │
   ▼
[A] Geometry (frozen)            VGGT-1B
   cameras, depth, point maps; metric scale + gravity estimated after
   │
   ▼
[B] Instances (frozen)           SAM 3 (detect + segment + track, one model)
   per-instance: label votes, multi-view crops, 3D point cloud
   │
   ▼
[C] Inverse procedural (ours)    one object-level model
   generator ID + generator parameters
   │
   ▼
[D] Placement (geometric)        floor plane, OBB, ICP refinement
   6-DoF pose + scale per object; room layout from planes
   │
   ▼
[E] Assembly                     Infinigen scene build + export
   .blend / USD / URDF with articulation
```

Design principle: **frozen foundation models for well-posed subproblems (A, B),
one trained model for the actual research problem (C), and geometry — not
learning — for placement (D).**

---

## 2. Module details

### A. Geometry — VGGT-1B (frozen)

- Input: sampled video frames (target 30–60 keyframes; subsample by camera motion).
- Output: intrinsics, extrinsics, per-frame depth, confidence. World point maps are
  back-projected from depth + cameras rather than taken from VGGT's point head.
- Model: original **VGGT-1B** (`facebook/VGGT-1B`, not gated, CC-BY-NC-4.0). VGGT-Ω is
  more accurate but its weights are gated by an automated review that rejected our
  request, and neither model outputs metric scale or gravity, so it would not
  remove the steps below.
- Metric scale and gravity are estimated after stage B (`geometry/scale.py`,
  `scripts/run_scale.py`): gravity from the floor plane (else the walls, else the
  camera orientation); scale is the weighted median of known-size guesses (camera
  height, ceiling height, door / fridge / dishwasher heights), with user-measured
  heights (`--known`) overriding the priors. Outputs stay in model units; `scale`
  converts.
- Deliverable: `geometry.npz` per scene with cameras, depth, confidence, gravity
  vector, metric scale factor (format: `real2proc.io.geometry`).

### B. Instances — detection + tracking (frozen)

- **One model, SAM 3**, for detection, instance segmentation and tracking. Its text
  ("concept") prompts find every instance of a noun phrase and return masks, boxes and
  scores; its video mode tracks them so each object gets one persistent instance ID —
  do *not* label per frame independently. No separate detector (Grounding DINO /
  OWLv2) and no separate SAM 2 tracker.
- Prompt vocabulary = one noun phrase per Infinigen generator ("cabinet", "chest of
  drawers", "dishwasher", ...); the prompt that produced a track is its category vote.
- Run through Hugging Face `transformers` (`Sam3VideoModel`, `facebook/sam3`, gated
  checkpoint): the official `facebookresearch/sam3` package requires Python >= 3.12,
  which conflicts with Infinigen's 3.11 pin; verify `transformers` on 3.11 at install.
- Per-instance aggregation:
  - category = majority vote over frames (weighted by mask area / detector score)
  - multi-view crops = top-K frames by visibility and viewing-angle diversity
  - object point cloud = union of masked back-projected depth, confidence-filtered
- Deliverable: `instances.json` + per-instance crops and `.ply` point cloud.

### C. Inverse procedural model (ours — the core research contribution)

**Formulation.** One network per scene-object, shared across all generators:

- Input: K multi-view crops (DINOv2/v3 features) + object point cloud (PointNet-style
  encoder or rendered depth views) + detected category as a prior.
- Output heads:
  1. Generator ID (classification over Infinigen Indoors generators; the detector
     label is a strong prior but can be overridden).
  2. Generator parameters, with the output space conditioned on the predicted
     generator.

**Do not use plain regression for parameters.** Infinigen parameter spaces are
heterogeneous (continuous, discrete, boolean, seeds) and highly non-smooth; L2
regression averages over multimodal solutions and produces implausible objects.
The model is a diffusion model, optionally refined per object:

| Stage | Approach | Notes |
|---|---|---|
| C1 | **Generative inverse model** | Diffusion over parameter vectors conditioned on image + geometry features, following DI-PCG (CVPR 2025) but extended to multi-view + point-cloud conditioning. Handles multimodality natively. No retrieval baseline stage: we go straight to diffusion. |
| C2 | **Analysis-by-synthesis refinement** | Gradient-free search (CMA-ES, few iterations) starting from C1 samples, comparing rendered silhouettes / depth to observed masks / VGGT depth. Infinigen is slow, so budget ≤ 20 evaluations per object. |

**Shared C1 model on the DI-PCG backbone.** DI-PCG trains one DiT per generator. Its
DiT already makes one token per parameter (`x_embedder = Linear(1, hidden)`), so one
model can serve all 32 generators (18 articulated + 14 static furniture; encoded dims 9
for sidetable_desk up to 235 for lamp) with
small changes in `inverse/dipcg/`:

1. *Variable length:* each batch holds one generator, so there's no padding and no
   self-attention mask (timm's `Attention` takes none); `input_size` = max dim (235)
   and the fixed sin-cos `pos_embed` is sliced to `[:, :T]`. The batch sampler in
   `inverse/data/` groups samples by generator.
2. *Generator identity:* a learned generator embedding (`nn.Embedding(18, hidden)`)
   added to the timestep conditioning, plus a learned per-parameter embedding (one row
   per slot across all generators, ~1.5k rows), so token *i* is "cabinet width" vs.
   "lamp shade radius" rather than just position *i*. `forward(x, t, y, generator)`.
3. *Loss mask:* `training_losses` averages the MSE only over slots with `x_mask = 1`
   (padding of variable-length vectors, unreachable values). Needed for per-generator
   models too.
4. *Sampling:* initial noise of shape `(B, 1, dim[g])` for the chosen generator.

Training one generator is the shared model restricted to one generator, so this is
also the per-generator baseline. Start with cabinet, drawer, door, refrigerator.

**Training data.** Infinigen itself is the label generator
(`synth/objects/datagen.py`, `scripts/gen_data.py`). For each generator: sample
parameters from Infinigen's prior → build asset → render 24 views (RGBA with
transparent background, depth, cameras; Cycles on the GPU, 256 px) under randomized
lighting and cameras. Output follows DI-PCG's dataset layout: per generator, one folder
per object (`params.txt`, `sample.json` with encoded `x` / `x_mask` and cameras, one
RGBA + depth PNG per view), `params_dict.txt`, and `train_list_mv.txt` /
`test_list_mv.txt` (split by object, 10% test); `generators.json` at the root fixes
generator ids, dims and slot offsets for the shared model. On Slurm, one command
(`scripts/slurm/gen_data.sh`) submits the render array (one GPU task = n samples
of one generator, seeded by its job id, following the infinigen_workspaces pattern)
and an index job that writes the list files once the array ends. DINOv2 features are
computed during training rather than cached per image as in DI-PCG (that cache would be
~20x the images).

**Domain randomization: clean data, noise in the loader.** Real inputs are crops
from phone video: occluded, truncated, cluttered, unevenly lit, with imperfect SAM 3
masks and noisy VGGT geometry. Rendered data stays clean so noise can be changed or ablated
without re-rendering and is fresh each epoch; only what needs Blender is rendered in.

| Noise | Where |
|---|---|
| Random lights + ambient (done); HDRI environment maps (to add) | render |
| Floor / back wall for contact shadows (optional) | render |
| Background: composite real indoor images (e.g. ScanNet++ frames) | loader |
| Occlusion: paste other samples' objects in front, depth-tested; 2D cut-outs | loader |
| Truncation: random crops cutting the object at the frame edge | loader |
| SAM 3–like mask errors: erode / dilate / jitter / dropout | loader |
| Camera: colour jitter, blur, JPEG, sensor noise | loader |
| VGGT-like geometry noise: depth / point noise, holes, scale error | loader |
| View dropout: random subset of the 24 views | loader |

Cap occlusion of the parts that determine parameters (or ramp it up), and check the
sim-to-real gap on a few real crops before tuning the noise much. Domain
randomization and frozen foundation-model features are the main sim-to-real
mitigations.

**Articulated generators first.** Target Infinigen-Sim / Infinigen-Articulated
categories (cabinets, drawers, doors, fridges, ovens, etc.) as the initial scope —
this is where Real2Proc differs from every mesh-reconstruction baseline, and the
kinematic tree comes for free with the recovered parameters.

### D. Placement (geometric, no learning)

Implemented (first pass): `placement/obb.py`, `placement/icp.py`,
`scripts/run_placement.py` -> `placements.json`. Steps 1, 3 and 4 below, with ICP
over yaw, position and per-axis stretch from four quarter-turn starts; the bottom is
held on the floor or on the lowest seen point. Step 2 is its own stage, `room/layout.py`,
`scripts/run_room.py` -> `room.json`: wall planes (objects masked out) snapped to a
rectangle, unseen sides closed past the scan, ceiling or 2.6 m, room type from the
objects; doors and windows located in their walls by casting their masks onto the
wall plane (`room/openings.py`; cabinet doors, in front of the wall, are rejected);
assembly builds it with Infinigen's `PredefinedFloorPlanSolver` plus skirting boards,
cuts the openings and fills them with the stage C door / window assets stretched to
fit. Wall / floor / ceiling materials: the Infinigen (class, seed) whose library render
is closest to keyframe crops of that surface (class by DINOv2, seed by colour;
`room/materials.py`). Not done yet: setting the door / window size params from the
opening instead of stretching, non-rectangular rooms, masking objects SAM 3 dropped as
`ignore` (e.g. a bed) out of the floor crops. Step 5 is not done yet. A
render-and-compare refinement (rendered depth and silhouettes against VGGT depth and
SAM 3 masks per keyframe) would constrain the unseen sides; not done yet.

1. Fit floor plane from VGGT points (use gravity estimate to constrain the normal).
2. Fit wall planes → room polygon → feed Infinigen's room/layout generator.
3. Per instance: upright oriented bounding box on the object point cloud →
   initial position, yaw, extent.
4. Generate the asset from predicted parameters, then **ICP** the generated mesh
   against the object point cloud to refine yaw and residual scale.
5. Resolve interpenetration and floor contact with Infinigen's placement
   constraints.

### E. Assembly and export

Implemented (first pass): `assembly/scene.py`, `assembly/stretch.py`,
`scripts/run_assembly.py` -> `scene.json`, `sim/<id>/` (URDF with the stretch built in),
`scene.glb`, `scene.blend`, and the room from `room.json` (`assembly/room.py`: Infinigen
walls, floor and ceiling in the .blend, quads in the glb, `sim/room.urdf`).
`scripts/run_pipeline.py` runs A-E. Not done yet: a whole-scene MJCF, and feeding the
measured size back into the generators' size params instead of stretching.

- Instantiate all assets with recovered parameters and poses in one Infinigen scene.
- Export `.blend`, USD, and per-object URDF/MJCF (articulated objects).
- Keep a `scene.json` "program" listing every object's generator, parameters, and
  pose so the scene is re-generable and editable.

---

## 3. Evaluation

### Synthetic benchmark (build this first)

Generate Infinigen Indoors scenes → render camera trajectories as video → run the
full pipeline → compare against ground truth. Gives clean, stage-wise metrics:

| Stage | Metric |
|---|---|
| A | camera pose error (ATE/RPE), depth abs-rel, scale error |
| B | instance mask AP (box AP comes for free), tracking ID switches, category accuracy |
| C | generator-ID accuracy; parameter error (continuous: normalized MAE; discrete: accuracy); **geometric fidelity** of regenerated asset vs. GT asset (Chamfer, IoU); articulation: joint type/axis/limit accuracy |
| D | object pose error (translation, yaw), scale error, room layout IoU |
| End-to-end | scene-level Chamfer, object count precision/recall, "re-render and compare" PSNR/LPIPS against input frames |

### Real-video evaluation

- Datasets: ScanNet++ / ARKitScenes style indoor videos; a small self-captured set
  with phone video of rooms containing articulated furniture.
- Metrics: scene-level Chamfer against scan geometry, object-count P/R, human
  preference studies on editability and plausibility, and articulation
  correctness on objects we can physically open.

### Baselines

- Per-object image-to-3D (TRELLIS / InstantMesh style) + same placement → no
  articulation, non-editable.
- Diffusion only (C1) vs. diffusion + refinement (C2) ablation.
- URDFormer / Articulate-Anything on the articulated subset.

---

## 4. Milestones

| Phase | Weeks | Deliverable |
|---|---|---|
| **0. Setup** | 1–2 | Infinigen Indoors + Infinigen-Sim running; VGGT and SAM 3 inference scripts; generator inventory with parameter schemas. |
| **1. Synthetic benchmark** | 2–4 | Rendering pipeline for scenes → videos with GT; evaluation harness with the metrics above. |
| **2. Frozen front end (A+B)** | 4–6 | Instance aggregation producing crops + point clouds; stage A/B metrics on synthetic data. |
| **3. Generative inverse model (C1) + placement (D)** | 6–13 | Diffusion parameter model trained on synthetic data; first end-to-end result on synthetic scenes; first scene exported with articulated assets. |
| **4. Refinement (C2) + real video** | 13–17 | Analysis-by-synthesis loop; sim-to-real evaluation; domain randomization tuning. |
| **5. Write-up** | 17–20 | Paper draft, demo video, code release. |

---

## 5. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Scale ambiguity in geometry | VGGT has no metric scale; use known-size priors (doors ~2 m, counters ~0.9 m) and check scale error on the synthetic benchmark. |
| Infinigen generators don't cover the object | Predict "no generator" and fall back to a generic box/retrieved mesh; report coverage explicitly. |
| Parameter non-smoothness / multimodality | Diffusion instead of regression; evaluate on geometric fidelity, not raw parameter error. |
| Sim-to-real appearance gap | Frozen DINO features, heavy domain randomization, geometry conditioning (point clouds transfer better than RGB). |
| Infinigen generation speed limits training data and refinement | Pre-render and cache the training set; cap C2 evaluations; parallelize across objects. |
| Occlusion / partial views | Multi-view aggregation; train with synthetic occluders; point-cloud completion priors. |

---

## 6. Repository layout

```
src/real2proc/
  io/            # schemas + loaders for geometry.npz, instances.json, scene.json (no heavy deps)
  procgen/       # Infinigen generator registry, param schemas, build_asset()
  geometry/      # VGGT wrapper, keyframe selection, scale/gravity
  instances/     # SAM 3 detection / segmentation / tracking, aggregation
  inverse/
    data/        # dataset loaders for rendered training data
    dipcg/       # C1 model + diffusion, copied from DI-PCG (research-only license)
    refine/      # C2 (analysis-by-synthesis via procgen)
  placement/     # plane fitting, OBB, ICP, layout
  assembly/      # scene build, .blend/USD/URDF/MJCF export
  synth/
    scenes/      # benchmark scenes → videos + GT
    objects/     # per-generator multi-view training renders
  eval/          # metrics and harness
  pipeline.py    # end-to-end runner (stage A→E, cached per-stage outputs)
configs/
scripts/
tests/
envs/            # real2proc.yml (Python 3.11)
third_party/     # infinigen, vggt (git submodules); SAM 3 via transformers
data/  outputs/  # gitignored
pyproject.toml
```

**One environment.** Everything runs in a single `real2proc` conda env on Python 3.11,
which Infinigen pins (`python==3.11.*`, `bpy==4.2.0`). Where Infinigen's dependency
pins conflict with the ML stack, resolve the conflict in that env and record the pin in
`pyproject.toml`. Stages still communicate through the on-disk formats in
`real2proc.io`, so each stage can be run and cached independently.

---

## 7. Key references

- VGGT (CVPR 2025) — feed-forward cameras and depth. VGGT-Ω (CVPR 2026) is its successor (weights gated; not used).
- SAM 3 (Segment Anything with Concepts) — open-vocabulary detection, instance segmentation and video tracking in one model.
- Infinigen Indoors (CVPR 2024), Infinigen-Sim / Infinigen-Articulated (2025) — generators and articulation export.
- DI-PCG (CVPR 2025) — diffusion-based inverse procedural generation on Infinigen generators.
- URDFormer, Articulate-Anything — real-to-sim articulated object recovery baselines.
- "Reconstructing Animals and the Wild" — documented limitations of inverting Infinigen parameters.
