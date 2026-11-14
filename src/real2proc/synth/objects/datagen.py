"""Training / eval data generator for the inverse model (C1), written in DI-PCG's
dataset layout (one folder per object, one PNG per view, list files per split).

One sample = one generator asset under Infinigen's own prior, rendered from 24 views
with randomized cameras and lighting (Cycles on the GPU, or EEVEE; transparent
background). One ``generate_samples`` call (one Slurm array task) renders n samples of
one generator for one split; ``build_index`` then writes the list files:

    <out>/
      generators.json                  fixed generator order for a shared model: id,
                                       dim, offset of its slots, encoding fingerprint
      <generator>/
        params_dict.txt                schema + encoding layout (JSON)
        train_list_mv.txt              one view per line: "<id>/<id>_<view>.png"
        test_list_mv.txt
        <id>/                          id = "<task seed>_<i:03d>"
          params.txt                   raw params (JSON), as in DI-PCG
          sample.json                  encoded x / x_mask, cameras (K, c2w per view,
                                       OpenCV axes), bbox, build seed, lighting, split
          <id>_<view:02d>.png          RGBA, alpha = coverage, background transparent
          <id>_<view:02d>_depth.png    uint16 millimetres along the camera axis, 0 = bg
        manifests/<split>_<seed>.txt   list lines of each task (``build_index`` input)

    from real2proc.synth.objects.datagen import generate_samples, build_index, read_sample
    generate_samples("drawer", 100, seed=7, out_root="data/synth/objects", split="train")
    build_index("data/synth/objects")
    s = read_sample("data/synth/objects/drawer/7_000")

Like DI-PCG, the split is by object and the list files are what a Dataset reads
(``id = line.split("/")[0]``). ``read_sample`` refuses a sample whose encoding
fingerprint differs from the current schema / layout; re-encode from params.txt then.
A sample takes about 0.9 MB (24 views at 256 px, 49 files).

Params come from a native build (``autoschema.record_build``), so each sample costs one
build. Geometry is a pure function of ``params``; ``seed`` drives material shader
internals, so ``Generator.build(params, seed)`` reproduces the asset. Joints are at
rest. With Cycles, glass is see-through in alpha (it still has depth).

Asset frame: Z up, the object's front faces +X (azimuth 0). Cycles (default, OptiX /
CUDA, denoised) takes ~0.15 s per 256 px view on an RTX 5080.

Needs bpy + Infinigen and an NVIDIA GPU (real2proc env). ``sample_cameras``,
``read_sample`` and ``build_index`` don't.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import zlib
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ENGINES = {"cycles": "CYCLES", "eevee": "BLENDER_EEVEE_NEXT"}
CLIP_END = 100.0  # metres; the depth pass gives this value for background pixels
OPENCV_FROM_BLENDER = np.diag([1.0, -1.0, -1.0, 1.0])  # camera axes: flip y and z


@dataclass(frozen=True)
class RenderConfig:
    resolution: int = 256
    n_views: int = 24
    engine: str = "cycles"  # "cycles" (path traced, GPU) | "eevee" (raster, faster)
    samples: int = 64  # per pixel; Cycles output is denoised
    fov_deg: tuple[float, float] = (40.0, 70.0)
    azimuth_deg: tuple[float, float] = (-90.0, 90.0)  # 0 = in front of the object (+X)
    elevation_deg: tuple[float, float] = (-5.0, 45.0)
    # angular size of the bounding sphere relative to the field of view
    fill: tuple[float, float] = (0.55, 0.9)
    target_jitter: float = 0.1  # look-at offset, std in units of the bounding radius
    roll_deg: float = 5.0  # std
    n_lights: tuple[int, int] = (1, 3)
    eevee_raytracing: bool = False  # EEVEE screen-space reflections (slower)


# ------------------------------------------------------------------ cameras (no bpy)


def look_at(eye, target, roll: float = 0.0) -> np.ndarray:
    """Blender camera-to-world [4, 4] (camera looks down -Z, +Y up) from ``eye`` to
    ``target`` with world +Z up, rolled by ``roll`` radians about the view axis."""
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    fwd = target - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-6:  # looking straight up / down
        right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    c, s = np.cos(roll), np.sin(roll)
    right, up = c * right + s * up, -s * right + c * up
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = right, up, -fwd, eye
    return m


def intrinsics(fov: float, resolution: int) -> np.ndarray:
    """Pinhole K for a square image with field of view ``fov`` (radians)."""
    f = resolution / 2 / np.tan(fov / 2)
    c = resolution / 2
    return np.array([[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]])


def sample_cameras(center, radius: float, cfg: RenderConfig, rng: np.random.Generator):
    """``cfg.n_views`` random views of a bounding sphere; list of dicts with ``fov``
    (radians), ``K``, ``c2w`` (OpenCV), ``c2w_blender`` and the sampled angles."""
    center = np.asarray(center, float)
    views = []
    # stratify azimuth so views spread over the range
    lo, hi = cfg.azimuth_deg
    edges = np.linspace(lo, hi, cfg.n_views + 1)
    azimuths = rng.uniform(edges[:-1], edges[1:])
    rng.shuffle(azimuths)
    for az_deg in azimuths:
        el_deg = rng.uniform(*cfg.elevation_deg)
        fov = np.deg2rad(rng.uniform(*cfg.fov_deg))
        fill = rng.uniform(*cfg.fill)
        dist = radius / np.sin(fill * fov / 2)
        az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
        direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        target = center + rng.normal(0, cfg.target_jitter * radius, 3)
        roll = np.deg2rad(rng.normal(0, cfg.roll_deg))
        c2w_bl = look_at(center + dist * direction, target, roll)
        views.append(
            {
                "fov": float(fov),
                "K": intrinsics(fov, cfg.resolution),
                "c2w": c2w_bl @ OPENCV_FROM_BLENDER,
                "c2w_blender": c2w_bl,
                "azimuth_deg": float(az_deg),
                "elevation_deg": float(el_deg),
                "distance": float(dist),
            }
        )
    return views


def sample_seed(name: str, index: int, task_seed: int = 0, attempt: int = 0) -> int:
    """Build seed for sample ``index`` of a ``name`` task (stable across runs)."""
    ss = np.random.SeedSequence([task_seed, zlib.crc32(name.encode()), index, attempt])
    return int(ss.generate_state(1)[0] & 0x7FFFFFFF)


# ------------------------------------------------------------------ Blender scene


def _setup_cycles(sc, samples: int) -> str:
    """GPU path tracing (OptiX, else CUDA) with denoising. Raises if there is no GPU
    rather than silently rendering on the CPU (~50x slower). Returns the device name."""
    import bpy

    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        prefs.compute_device_type = kind
        prefs.refresh_devices()
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            break
    else:
        raise RuntimeError("Cycles found no OptiX / CUDA GPU")
    for d in prefs.devices:
        d.use = d.type == kind
    sc.cycles.device = "GPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = "OPTIX" if kind == "OPTIX" else "OPENIMAGEDENOISE"
    # glass shows the (transparent) background instead of the world colour, so a
    # composited background is seen through windows / oven doors
    sc.cycles.film_transparent_glass = True
    return f"{kind} {gpus[0].name}"


@contextmanager
def _silence_stdout():
    """Send the process's stdout (file descriptor 1, which Blender's C code writes to)
    to /dev/null. Errors still reach stderr."""
    sys.stdout.flush()
    saved = os.dup(1)
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)
    try:
        yield
    finally:
        os.dup2(saved, 1)
        os.close(saved)
        os.close(devnull)


class Stage:
    """Render settings, compositor (depth to EXR), camera; reused for every sample."""

    def __init__(self, cfg: RenderConfig):
        import bpy

        self.cfg = cfg
        self.tmp = Path(tempfile.mkdtemp(prefix="r2p_render_"))
        for o in list(bpy.data.objects):  # factory-startup cube / light / camera
            bpy.data.objects.remove(o, do_unlink=True)

        sc = self.scene = bpy.context.scene
        if cfg.engine not in ENGINES:
            raise ValueError(f"engine must be one of {sorted(ENGINES)}, got {cfg.engine!r}")
        sc.render.engine = ENGINES[cfg.engine]
        sc.render.resolution_x = sc.render.resolution_y = cfg.resolution
        sc.render.resolution_percentage = 100
        sc.render.film_transparent = True
        sc.render.image_settings.file_format = "PNG"
        sc.render.image_settings.color_mode = "RGBA"
        sc.render.image_settings.color_depth = "8"
        if cfg.engine == "cycles":
            self.device = _setup_cycles(sc, cfg.samples)
        else:
            self.device = "GPU (EEVEE)"
            sc.eevee.taa_render_samples = cfg.samples
            sc.eevee.use_raytracing = cfg.eevee_raytracing
        sc.frame_set(1)
        bpy.context.view_layer.use_pass_z = True

        sc.use_nodes = True
        tree = sc.node_tree
        tree.nodes.clear()
        rl = tree.nodes.new("CompositorNodeRLayers")
        comp = tree.nodes.new("CompositorNodeComposite")
        tree.links.new(rl.outputs["Image"], comp.inputs["Image"])
        out = tree.nodes.new("CompositorNodeOutputFile")
        out.base_path = str(self.tmp)
        out.format.file_format = "OPEN_EXR"
        out.format.color_mode = "RGB"
        out.format.color_depth = "32"
        out.file_slots[0].path = "depth"
        tree.links.new(rl.outputs["Depth"], out.inputs[0])
        self.depth_file = self.tmp / f"depth{sc.frame_current:04d}.exr"

        cam_data = bpy.data.cameras.new("r2p_camera")
        cam_data.sensor_fit = "AUTO"
        cam_data.clip_start, cam_data.clip_end = 0.01, CLIP_END
        self.camera = bpy.data.objects.new("r2p_camera", cam_data)
        sc.collection.objects.link(self.camera)
        sc.camera = self.camera

        if sc.world is None:
            sc.world = bpy.data.worlds.new("r2p_world")
        sc.world.use_nodes = True
        self.background = sc.world.node_tree.nodes["Background"]

    def close(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def render_view(self, view: dict) -> tuple[np.ndarray, np.ndarray]:
        """Render one view; returns (rgba [H, W, 4] uint8, depth [H, W] float32 with
        0 = background)."""
        import bpy
        from mathutils import Matrix
        from PIL import Image

        self.camera.matrix_world = Matrix(view["c2w_blender"].tolist())
        self.camera.data.angle = view["fov"]
        self.scene.render.filepath = str(self.tmp / "rgba.png")
        with _silence_stdout():  # Blender prints ~50 progress lines per render
            bpy.ops.render.render(write_still=True)
        with Image.open(self.tmp / "rgba.png") as im:
            rgba = np.asarray(im.convert("RGBA")).copy()

        img = bpy.data.images.load(str(self.depth_file), check_existing=False)
        try:
            img.colorspace_settings.is_data = True
            w, h = img.size
            px = np.empty(w * h * img.channels, dtype=np.float32)
            img.pixels.foreach_get(px)
        finally:
            bpy.data.images.remove(img)
        depth = px.reshape(h, w, -1)[::-1, :, 0].copy()  # Blender rows are bottom-up
        depth[depth >= 0.99 * CLIP_END] = 0.0
        return rgba, depth


def randomize_lighting(
    center, radius: float, cfg: RenderConfig, rng: np.random.Generator, stage: Stage
) -> dict:
    """Ambient world colour + 1-3 key lights (area / sun / point) around the front;
    returns a description for meta.json. Lights are new objects (removed with the
    sample's other datablocks)."""
    import bpy

    center = np.asarray(center, float)
    ambient = _tint(rng, max_sat=0.15)
    ambient_strength = float(rng.uniform(0.2, 1.0))
    stage.background.inputs["Color"].default_value = (*ambient, 1.0)
    stage.background.inputs["Strength"].default_value = ambient_strength

    lights = []
    for k in range(int(rng.integers(cfg.n_lights[0], cfg.n_lights[1] + 1))):
        kind = str(rng.choice(["AREA", "SUN", "POINT"], p=[0.5, 0.25, 0.25]))
        az = np.deg2rad(rng.uniform(-150, 150))
        el = np.deg2rad(rng.uniform(10, 80))
        direction = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        dist = radius * rng.uniform(2.0, 5.0)
        irradiance = float(rng.uniform(1.0, 6.0))  # W/m^2 at the object, like sun strength
        color = _tint(rng, max_sat=0.25)
        data = bpy.data.lights.new(f"r2p_light{k}", kind)
        data.color = color
        if kind == "SUN":
            data.energy = irradiance
            data.angle = np.deg2rad(rng.uniform(0.5, 10))
        elif kind == "AREA":
            data.energy = irradiance * np.pi * dist**2
            data.size = radius * rng.uniform(0.5, 2.0)
        else:
            data.energy = irradiance * 4 * np.pi * dist**2
            data.shadow_soft_size = radius * rng.uniform(0.05, 0.5)
        obj = bpy.data.objects.new(f"r2p_light{k}", data)
        stage.scene.collection.objects.link(obj)
        from mathutils import Matrix

        obj.matrix_world = Matrix(look_at(center + dist * direction, center).tolist())
        lights.append(
            {
                "type": kind,
                "azimuth_deg": float(np.rad2deg(az)),
                "elevation_deg": float(np.rad2deg(el)),
                "distance": float(dist),
                "irradiance": irradiance,
                "color": [float(c) for c in color],
            }
        )
    return {
        "ambient_color": [float(c) for c in ambient],
        "ambient_strength": ambient_strength,
        "lights": lights,
    }


def _tint(rng: np.random.Generator, max_sat: float) -> tuple[float, float, float]:
    import colorsys

    return colorsys.hsv_to_rgb(rng.uniform(), rng.uniform(0, max_sat), 1.0)


# ------------------------------------------------------------------ samples


def build_native(name: str, seed: int):
    """(obj, params) from Infinigen's prior. Helper objects the factory leaves next to
    the asset (parts its geometry nodes read through Object Info, e.g. cabinet doors)
    are hidden from renders; they are removed with the sample's other datablocks."""
    import bpy
    from infinigen.core.util import blender as butil

    from real2proc.procgen import autoschema
    from real2proc.procgen.generator import get_generator

    gen = get_generator(name)
    before = set(bpy.data.objects)
    obj, draws = autoschema.record_build(name, seed, keep_object=True)
    keep = {obj, *obj.children_recursive}
    stray = [o for o in bpy.data.objects if o not in before and o not in keep]
    for o in stray:
        o.hide_render = True
    try:
        params = gen.params_from_draws(draws)
        gen.schema.validate(params)
    except Exception:
        butil.delete(obj)
        raise
    return obj, params


def render_sample(
    name: str,
    index: int,
    cfg: RenderConfig,
    stage: Stage,
    task_seed: int = 0,
    max_attempts: int = 5,
) -> dict:
    """Build and render sample ``index`` of ``name``; returns its arrays and labels
    (``write_sample`` writes it)."""
    import bpy

    from real2proc.procgen.bpy_cleanup import cleanup_new_datablocks
    from real2proc.procgen.build import face_vertices
    from real2proc.procgen.generator import UnknownDrawError

    t0 = time.time()
    with cleanup_new_datablocks():
        for attempt in range(max_attempts):
            seed = sample_seed(name, index, task_seed, attempt)
            try:
                obj, params = build_native(name, seed)
                break
            except UnknownDrawError:
                if attempt == max_attempts - 1:
                    raise

        co, _ = face_vertices(obj)
        mw = np.array(obj.matrix_world)
        co = co @ mw[:3, :3].T + mw[:3, 3]
        lo, hi = co.min(0), co.max(0)
        center = (lo + hi) / 2
        radius = float(np.linalg.norm(hi - lo) / 2)

        rng = np.random.default_rng(seed)
        lighting = randomize_lighting(center, radius, cfg, rng, stage)
        views = sample_cameras(center, radius, cfg, rng)
        rendered = [stage.render_view(v) for v in views]

    bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    return {
        "index": index,
        "seed": seed,
        "params": params,
        "rgba": np.stack([r[0] for r in rendered]),
        "depth": np.stack([r[1] for r in rendered]),
        "K": np.stack([v["K"] for v in views]).astype(np.float32),
        "c2w": np.stack([v["c2w"] for v in views]).astype(np.float32),
        "bbox": np.stack([lo, hi]).astype(np.float32),
        "lighting": lighting,
        "seconds": time.time() - t0,
    }


# ------------------------------------------------------------------ DI-PCG layout

DEPTH_SCALE = 1000.0  # depth PNGs: uint16 millimetres
SPLITS = ("train", "test")
LIST_FILES = {"train": "train_list_mv.txt", "test": "test_list_mv.txt"}


def sample_id(seed: int, index: int) -> str:
    return f"{seed}_{index:03d}"


def manifest_path(out_root, name: str, split: str, seed: int) -> Path:
    return Path(out_root) / name / "manifests" / f"{split}_{seed}.txt"


def write_sample(row: dict, sample_dir: Path, info: dict) -> list[str]:
    """Write one rendered sample (``render_sample`` output plus x / x_mask) to
    ``sample_dir``, via a temp dir renamed when complete. Returns its list lines."""
    from PIL import Image

    sid = sample_dir.name
    tmp = sample_dir.with_name(f".{sid}.tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    lines = []
    for v in range(len(row["rgba"])):
        stem = f"{sid}_{v:02d}"
        Image.fromarray(row["rgba"][v]).save(tmp / f"{stem}.png")
        mm = np.round(row["depth"][v].astype(np.float64) * DEPTH_SCALE)
        Image.fromarray(mm.clip(0, 65535).astype(np.uint16)).save(tmp / f"{stem}_depth.png")
        lines.append(f"{sid}/{stem}.png")
    (tmp / "params.txt").write_text(json.dumps(row["params"], default=_json_default))
    meta = {
        **info,
        "index": row["index"],
        "seed": row["seed"],
        "x": row["x"].tolist(),
        "x_mask": row["x_mask"].tolist(),
        "K": row["K"].tolist(),
        "c2w": row["c2w"].tolist(),
        "bbox": row["bbox"].tolist(),
        "lighting": row["lighting"],
        "seconds": round(row["seconds"], 2),
    }
    (tmp / "sample.json").write_text(json.dumps(meta))
    tmp.rename(sample_dir)
    return lines


def generate_samples(
    name: str,
    n: int,
    seed: int,
    out_root,
    split: str = "train",
    cfg: RenderConfig = RenderConfig(),
    stage: Stage | None = None,
) -> dict:
    """Render ``n`` samples of ``name`` from task seed ``seed`` into
    ``<out_root>/<name>/<seed>_<i>/`` and list them in the task's manifest (appended
    after each sample, so a crashed task keeps what it finished). Raises if ``seed``
    was already used for ``name``.

    A sample that fails is skipped (its error is returned).
    Returns {"manifest", "done": [ids], "failed": {index: error}}.
    """
    from real2proc.inverse.encoding import ParamEncoding
    from real2proc.procgen.schema import SCHEMAS

    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    gen_dir = Path(out_root) / name
    if any((gen_dir / "manifests").glob(f"*_{seed}.txt")):
        raise FileExistsError(f"{name}: seed {seed} already used in {gen_dir}; use another seed")
    manifest = manifest_path(out_root, name, split, seed)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.touch()

    enc = ParamEncoding(SCHEMAS[name])
    own_stage = stage is None
    stage = stage or Stage(cfg)
    info = {
        "generator": name,
        "split": split,
        "task_seed": seed,
        "encoding": enc.fingerprint,
        "render": {**asdict(cfg), "device": stage.device},
    }
    done, failed = [], {}
    try:
        for i in range(n):
            try:
                row = render_sample(name, i, cfg, stage, seed)
                row["x"], row["x_mask"] = enc.encode(row["params"])
                lines = write_sample(row, gen_dir / sample_id(seed, i), info)
            except Exception as e:  # noqa: BLE001 -- keep the task going; report at the end
                failed[i] = f"{type(e).__name__}: {e}"
                print(f"FAILED {name} sample {i}: {failed[i]}", flush=True)
                continue
            with open(manifest, "a") as f:
                f.write("".join(line + "\n" for line in lines))
            done.append(sample_id(seed, i))
            print(f"{name} sample {i + 1}/{n}: {row['seconds']:.1f}s", flush=True)
    finally:
        if own_stage:
            stage.close()
    return {"manifest": manifest, "done": done, "failed": failed}


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (tuple, set, np.ndarray)):
        return list(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


# ------------------------------------------------------------------ index and reading (no bpy)


def build_index(out_root) -> dict:
    """Write the list files and params_dict.txt of every generator folder from its task
    manifests, and generators.json at the root. Safe to re-run (e.g. after more tasks).

    generators.json covers every known generator in a fixed order (existing order kept,
    new generators appended), so a shared model's generator ids and slot offsets stay
    valid as data is added. Returns its contents."""
    from real2proc.inverse.encoding import ParamEncoding
    from real2proc.procgen.schema import SCHEMAS

    out = Path(out_root)
    gfile = out / "generators.json"
    order = (
        [g["name"] for g in json.loads(gfile.read_text())["generators"]] if gfile.exists() else []
    )
    order += [g for g in sorted(SCHEMAS) if g not in order]

    entries, offset = [], 0
    for gid, name in enumerate(order):
        enc = ParamEncoding(SCHEMAS[name])
        entry = {"name": name, "id": gid, "dim": enc.dim, "offset": offset}
        entry["encoding"] = enc.fingerprint
        offset += enc.dim
        gen_dir = out / name
        if (gen_dir / "manifests").is_dir():
            params_dict = {
                "generator": name,
                "encoding": enc.fingerprint,
                "dim": enc.dim,
                "slots": [[s.name, s.kind, s.start, s.stop] for s in enc.slots],
                "schema": SCHEMAS[name].to_dict(),
            }
            (gen_dir / "params_dict.txt").write_text(json.dumps(params_dict, default=str))
            for split in SPLITS:
                lines = sorted(
                    line
                    for m in (gen_dir / "manifests").glob(f"{split}_*.txt")
                    for line in m.read_text().splitlines()
                    if line
                )
                (gen_dir / LIST_FILES[split]).write_text("".join(f"{x}\n" for x in lines))
                entry[split] = len({x.split("/")[0] for x in lines})
        entries.append(entry)
    index = {"generators": entries, "total_dim": offset}
    gfile.parent.mkdir(parents=True, exist_ok=True)
    gfile.write_text(json.dumps(index, indent=1))
    return index


def read_sample(sample_dir, check_encoding: bool = True) -> dict:
    """One sample folder: ``rgba`` [V, H, W, 4] uint8, ``depth`` [V, H, W] float32
    metres (0 = background), ``mask`` (depth > 0), ``K`` [V, 3, 3], ``c2w`` [V, 4, 4]
    (OpenCV axes), ``bbox`` [2, 3], ``x`` / ``x_mask`` [D] float32, ``params`` and the
    rest of sample.json.

    With ``check_encoding``, raises if x was encoded with a different schema / layout
    than the current one (re-encode it from params)."""
    from PIL import Image

    d = Path(sample_dir)
    meta = json.loads((d / "sample.json").read_text())
    if check_encoding:
        from real2proc.inverse.encoding import ParamEncoding
        from real2proc.procgen.schema import SCHEMAS

        current = ParamEncoding(SCHEMAS[meta["generator"]]).fingerprint
        if meta["encoding"] != current:
            raise ValueError(
                f"{d}: encoded with {meta['encoding']}, current encoding is {current}; "
                "re-encode x / x_mask from params.txt"
            )
    views = sorted(p for p in d.glob(f"{d.name}_*.png") if not p.stem.endswith("_depth"))
    rgba = np.stack([np.asarray(Image.open(p).convert("RGBA")) for p in views])
    depth = (
        np.stack(
            [
                np.asarray(Image.open(p.with_name(f"{p.stem}_depth.png")), dtype=np.float32)
                for p in views
            ]
        )
        / DEPTH_SCALE
    )
    out = {**meta, "rgba": rgba, "depth": depth, "mask": depth > 0}
    out["params"] = json.loads((d / "params.txt").read_text())
    for k in ("K", "c2w", "bbox", "x", "x_mask"):
        out[k] = np.asarray(meta[k], dtype=np.float32)
    return out
