"""Training data generator for the inverse model (C1): Infinigen samples, rendered and
encoded, written in shards ready to train on.

One sample = one generator asset under Infinigen's own prior, rendered from several
views with randomized cameras and lighting (Cycles on the GPU, or EEVEE; transparent
background), with its params already encoded (``inverse.encoding``). One call of
``generate_shard`` (one Slurm array task) renders n samples of one generator from one
shard seed into one file:

    <out>/<generator>/shard_<seed>.npz       (n samples, V = 24 views, R px)
        x        [n, D] float32    encoded params (``ParamEncoding(schema).encode``)
        x_mask   [n, D] float32    1 where x is a target (loss mask)
        rgba     [n, V, R, R, 4]   uint8; alpha = coverage, background transparent
        depth    [n, V, R, R]      float16, metres along the camera axis, 0 = background
        K        [n, V, 3, 3]      intrinsics
        c2w      [n, V, 4, 4]      camera-to-world, OpenCV axes (x right, y down, z fwd)
        bbox     [n, 2, 3]         object bbox (min, max), world = asset frame
        index, seed   [n]          sample index in the shard; its build seed
        params, lighting  [n]      JSON: raw params (to re-encode without re-rendering),
                                   lighting description
        meta               JSON: generator, shard seed, encoding fingerprint, dim,
                                   render config

    from real2proc.synth.objects.datagen import generate_shard, read_shard
    path = generate_shard("drawer", 100, seed=7, out_root="data/synth/objects")
    shard = read_shard(path)

``read_shard`` refuses a shard whose encoding fingerprint differs from the current
schema / layout; re-encode ``x`` from ``params`` then. Compressed, a sample takes about
0.9 MB (24 views at 256 px).

Params come from a native build (``autoschema.record_build``), so each sample costs one
build. Geometry is a pure function of ``params``; ``seed`` drives material shader
internals, so ``Generator.build(params, seed)`` reproduces the asset. Joints are at
rest. The background is transparent so a loader can composite any background; with
Cycles, glass is see-through in alpha too (it still has depth, so the mask covers it).

Asset frame: Z up, the object's front faces +X (azimuth 0). Cycles (default, OptiX /
CUDA, denoised) takes ~0.15 s per 256 px view on an RTX 5080; EEVEE (``engine="eevee"``)
is faster but compiles shaders for every new material (seconds each).

Needs bpy + Infinigen and an NVIDIA GPU (real2proc env). ``sample_cameras`` and
``read_shard`` don't.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import zlib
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


def sample_seed(name: str, index: int, shard_seed: int = 0, attempt: int = 0) -> int:
    """Build seed for sample ``index`` of a ``name`` shard (stable across runs)."""
    ss = np.random.SeedSequence([shard_seed, zlib.crc32(name.encode()), index, attempt])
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
    shard_seed: int = 0,
    max_attempts: int = 5,
) -> dict:
    """Build and render sample ``index`` of ``name``; returns its arrays and labels
    (one row of a shard, see ``SHARD_KEYS``)."""
    import bpy

    from real2proc.procgen.bpy_cleanup import cleanup_new_datablocks
    from real2proc.procgen.build import face_vertices
    from real2proc.procgen.generator import UnknownDrawError

    t0 = time.time()
    with cleanup_new_datablocks():
        for attempt in range(max_attempts):
            seed = sample_seed(name, index, shard_seed, attempt)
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
        "depth": np.stack([r[1] for r in rendered]).astype(np.float16),
        "K": np.stack([v["K"] for v in views]).astype(np.float32),
        "c2w": np.stack([v["c2w"] for v in views]).astype(np.float32),
        "bbox": np.stack([lo, hi]).astype(np.float32),
        "lighting": lighting,
        "seconds": time.time() - t0,
    }


# ------------------------------------------------------------------ shards

# per-sample arrays in a shard, stacked over its n samples
SHARD_KEYS = ("index", "seed", "x", "x_mask", "rgba", "depth", "K", "c2w", "bbox")


def shard_path(out_root, name: str, seed: int) -> Path:
    return Path(out_root) / name / f"shard_{seed}.npz"


def generate_shard(
    name: str,
    n: int,
    seed: int,
    out_root,
    cfg: RenderConfig = RenderConfig(),
    stage: Stage | None = None,
) -> dict:
    """Render ``n`` samples of ``name`` from shard seed ``seed`` into
    ``shard_<seed>.npz`` (written to a temp file and renamed when complete, so the file
    exists only if the shard finished). Raises if the shard already exists: every
    shard needs its own seed.

    A sample that fails is left out of the shard (its error is returned).
    Returns {"path" (None if every sample failed), "done": [...], "failed": {index: error}}.
    """
    from real2proc.inverse.encoding import ParamEncoding
    from real2proc.procgen.schema import SCHEMAS

    path = shard_path(out_root, name, seed)
    if path.exists():
        raise FileExistsError(f"{path} exists; use another seed")
    enc = ParamEncoding(SCHEMAS[name])
    own_stage = stage is None
    stage = stage or Stage(cfg)
    rows, failed = [], {}
    try:
        for i in range(n):
            try:
                row = render_sample(name, i, cfg, stage, seed)
                row["x"], row["x_mask"] = enc.encode(row["params"])
                rows.append(row)
                print(f"{name} sample {i + 1}/{n}: {row['seconds']:.1f}s", flush=True)
            except Exception as e:  # noqa: BLE001 -- keep the shard going; report at the end
                failed[i] = f"{type(e).__name__}: {e}"
                print(f"FAILED {name} sample {i}: {failed[i]}", flush=True)
    finally:
        if own_stage:
            stage.close()
    if not rows:
        return {"path": None, "done": [], "failed": failed}

    meta = {
        "generator": name,
        "encoding": enc.fingerprint,
        "dim": enc.dim,
        "render": {**asdict(cfg), "device": stage.device},
        "seed": seed,
        "seconds": round(sum(r["seconds"] for r in rows), 2),
    }
    arrays = {k: np.stack([np.asarray(r[k]) for r in rows]) for k in SHARD_KEYS}
    text = {
        "params": np.array([json.dumps(r["params"], default=_json_default) for r in rows]),
        "lighting": np.array([json.dumps(r["lighting"]) for r in rows]),
        "meta": np.array(json.dumps(meta)),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays, **text)
    tmp.rename(path)
    return {"path": path, "done": [r["index"] for r in rows], "failed": failed}


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, (tuple, set, np.ndarray)):
        return list(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


# ------------------------------------------------------------------ reading (no bpy)


def read_shard(path, check_encoding: bool = True) -> dict:
    """All arrays of a shard (``SHARD_KEYS``, stacked over its n samples), plus
    ``params`` / ``lighting`` (lists of dicts), ``mask`` [n, V, H, W] (depth > 0) and
    ``meta``.

    With ``check_encoding``, raises if the shard's ``x`` was encoded with a different
    schema / layout than the current one (re-encode it from ``params``)."""
    with np.load(path) as z:
        out = {k: z[k] for k in SHARD_KEYS}
        meta = json.loads(str(z["meta"]))
        out["params"] = [json.loads(str(s)) for s in z["params"]]
        out["lighting"] = [json.loads(str(s)) for s in z["lighting"]]
    out["meta"] = meta
    out["mask"] = out["depth"] > 0
    if check_encoding:
        from real2proc.inverse.encoding import ParamEncoding
        from real2proc.procgen.schema import SCHEMAS

        current = ParamEncoding(SCHEMAS[meta["generator"]]).fingerprint
        if meta["encoding"] != current:
            raise ValueError(
                f"{path}: encoded with {meta['encoding']}, current encoding is {current}; "
                "re-encode x / x_mask from params"
            )
    return out
