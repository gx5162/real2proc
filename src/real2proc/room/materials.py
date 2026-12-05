"""Wall, floor and ceiling materials of the room from the video.

Infinigen gives a room's surfaces a material class picked by room type (plaster or tile
walls; wood, tile or a rug on the floor; plaster ceilings, ``decorate.room_walls`` ..);
the class draws its colours and pattern from the random seed. So a material is a
(class, seed) pair, and this module picks the pair that looks most like the video:

1. **Library** (``build_library``, once, bpy): every candidate class at ``seeds``
   seeds, rendered flat-on under even white light, as ``assembly`` will apply it
   (``apply_material``).
2. **Crops** (numpy): keyframe patches that are all floor, all one wall or all
   ceiling, by where their depth points lie in the room (objects masked out).
3. **Match**: among the candidate classes for the room's type, the class whose renders
   come closest to the crops in DINOv2 features (the pattern: smooth plaster, tiles,
   wood); then that class's seed closest in features and mean colour (hue and
   brightness). The (class, seed) per surface goes to room.json's ``materials``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

KINDS = ("wall", "floor", "ceiling")
LABELS = {"floor": 1, "wall": 2, "ceiling": 3}
LIBRARY_VERSION = 1
DEFAULT_LIBRARY = Path(__file__).resolve().parents[3] / "data" / "room_materials"


@dataclass
class Config:
    enabled: bool = True
    library: str = str(DEFAULT_LIBRARY)
    # library: seeds per class, render size (pixels) and Cycles samples
    seeds: int = 32
    render_size: int = 128
    render_samples: int = 16
    # pixels: floor up to floor_tol above z = 0; wall within wall_tol of a seen wall's
    # fitted plane and edge_margin from the floor and ceiling; ceiling within
    # floor_tol of a seen ceiling
    floor_tol: float = 0.1
    wall_tol: float = 0.08
    edge_margin: float = 0.3
    # crops: crop_px squares (keyframe pixels) at least min_cover one surface, at most
    # per_frame per keyframe and max_crops per surface
    crop_px: int = 96
    min_cover: float = 0.9
    per_frame: int = 2
    max_crops: int = 16
    min_crops: int = 2
    # the class with the closest DINOv2 feature wins; its seed by score = feature
    # cosine - chroma_weight * |chromaticity diff| - light_weight * |log lightness ratio|
    chroma_weight: float = 5.0
    light_weight: float = 0.3
    device: str = "cuda"

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown material settings: {sorted(unknown)}")
        return cls(**d)


# --------------------------------------------------------------------- Infinigen (bpy)


def candidates(kind: str, room_type: str) -> list[str]:
    """Import paths of the material classes Infinigen uses for ``kind`` in a room of
    ``room_type`` (``decorate.room_wall_fns`` ..)."""
    from infinigen.core import tags
    from infinigen.core.constraints.example_solver.room import decorate

    table = {"wall": decorate.room_wall_fns, "floor": decorate.room_floor_fns,
             "ceiling": decorate.room_ceiling_fns}[kind]  # fmt: skip
    return sorted({f"{c.__module__}.{c.__name__}" for c, _ in table[tags.Semantics(room_type)]})


def _resolve(name: str):
    import importlib

    module, cls = name.rsplit(".", 1)
    return getattr(importlib.import_module(module), cls)


def apply_material(objects: list, kind: str, name: str, seed: int):
    """Give ``objects`` the material ``name`` drawn with ``seed``, the way Infinigen's
    ``room_walls`` / ``room_floors`` / ``room_ceilings`` apply that class."""
    from infinigen.assets.utils.uv import unwrap_normal
    from infinigen.core import surface
    from infinigen.core.util.math import FixedSeed

    cls = _resolve(name)
    with FixedSeed(seed):
        gen = cls()
        kwargs = {}
        if kind == "wall" and cls.__name__ != "Brick":
            shape = np.random.choice(["square", "rectangle", "hexagon"])
            kwargs = {"vertical": True, "alternating": False, "shape": shape}
        if cls.__name__ == "Plaster":
            for o in objects:
                unwrap_normal(o, selection=None)
        surface.assign_material(objects, gen(**kwargs))


def build_library(out_dir: str | Path, cfg: Config, log=print) -> Path:
    """Render every candidate material of every room type at ``cfg.seeds`` seeds:
    ``<out_dir>/index.json`` + ``<kind>/<class>_<seed>.png``. Needs bpy."""
    import time

    import bpy

    from real2proc.io.room import ROOM_TYPES

    out_dir = Path(out_dir)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = cfg.render_samples
    scene.render.resolution_x = scene.render.resolution_y = cfg.render_size
    scene.view_settings.view_transform = "Standard"  # colours as they are, no tone curve
    world = bpy.data.worlds.new("even") if scene.world is None else scene.world
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        scene.cycles.device = "GPU"
    except Exception:  # noqa: BLE001 -- no GPU: Cycles renders on the CPU
        scene.cycles.device = "CPU"

    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 1.5  # a 1.5 m patch, about what a crop of a wall shows

    names = {kind: {rt: candidates(kind, rt) for rt in ROOM_TYPES} for kind in KINDS}
    entries = []
    t0 = time.time()
    for kind in KINDS:
        (out_dir / kind).mkdir(parents=True, exist_ok=True)
        for name in sorted({n for ns in names[kind].values() for n in ns}):
            for seed in range(cfg.seeds):
                for o in [o for o in bpy.data.objects if o.type == "MESH"]:
                    bpy.data.objects.remove(o, do_unlink=True)
                mesh = bpy.data.meshes.new("patch")
                mesh.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [],
                                 [(0, 1, 2, 3)])  # fmt: skip
                mesh.uv_layers.new(name="UVMap")
                patch = bpy.data.objects.new("patch", mesh)
                scene.collection.objects.link(patch)
                if kind == "wall":  # stand it up, as a wall faces the room
                    patch.rotation_euler = (np.pi / 2, 0, 0)
                    cam.location, cam.rotation_euler = (0, -3, 0), (np.pi / 2, 0, 0)
                else:
                    cam.location, cam.rotation_euler = (0, 0, 3), (0, 0, 0)
                bpy.context.view_layer.update()
                apply_material([patch], kind, name, seed)
                image = f"{kind}/{name.rsplit('.', 1)[1]}_{seed}.png"
                scene.render.filepath = str((out_dir / image).resolve())
                bpy.ops.render.render(write_still=True)
                entries.append({"kind": kind, "material": name, "seed": seed, "image": image})
            log(f"  {kind:7s} {name.rsplit('.', 2)[-2:]} x {cfg.seeds} ({time.time() - t0:.0f} s)")
    index = {"version": LIBRARY_VERSION, "seeds": cfg.seeds, "candidates": names,
             "entries": entries}  # fmt: skip
    (out_dir / "index.json").write_text(json.dumps(index, indent=1))
    return out_dir


# --------------------------------------------------------------------- crops (numpy)


def label_pixels(points: np.ndarray, objects: np.ndarray, valid: np.ndarray, room, cfg: Config):
    """(N, H, W) int8 surface labels (LABELS; 0 = none) of upright (N, H, W, 3) depth
    points; ``objects`` and ``valid`` are (N, H, W) bool."""
    z = points[..., 2]
    label = np.zeros(z.shape, np.int8)
    ok = valid & ~objects
    label[ok & (np.abs(z) < cfg.floor_tol)] = LABELS["floor"]
    inside = ok & (z > cfg.edge_margin) & (z < room.height - cfg.edge_margin)
    for w in room.walls:
        if w.observed and w.plane is not None:
            d = points @ np.asarray(w.plane[:3]) - w.plane[3]
            label[inside & (np.abs(d) < cfg.wall_tol)] = LABELS["wall"]
    if room.height_observed:
        label[ok & (np.abs(z - room.height) < cfg.floor_tol)] = LABELS["ceiling"]
    return label


def surface_crops(images: np.ndarray, labels: np.ndarray, kind: str, cfg: Config) -> list:
    """Up to ``max_crops`` RGB uint8 squares, ``crop_px`` wide, that are at least
    ``min_cover`` one surface: the most covered first, at most ``per_frame`` per
    keyframe. ``images`` (N, H, W, 3) uint8, ``labels`` from ``label_pixels``."""
    s = cfg.crop_px
    found = []
    for i in range(len(images)):
        m = (labels[i] == LABELS[kind]).astype(np.float64)
        if m.mean() * m.size < cfg.min_cover * s * s:
            continue
        c = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))  # summed-area table
        cover = (c[s:, s:] - c[:-s, s:] - c[s:, :-s] + c[:-s, :-s]) / (s * s)
        step = s // 2
        cand = [(cover[y, x], y, x) for y in range(0, cover.shape[0], step)
                for x in range(0, cover.shape[1], step) if cover[y, x] >= cfg.min_cover]  # fmt: skip
        taken = []
        for score, y, x in sorted(cand, reverse=True):
            if all(abs(y - ty) >= s or abs(x - tx) >= s for ty, tx in taken):
                taken.append((y, x))
                found.append((score, i, y, x))
            if len(taken) == cfg.per_frame:
                break
    found.sort(reverse=True)
    return [images[i, y : y + s, x : x + s] for _, i, y, x in found[: cfg.max_crops]]


# --------------------------------------------------------------------- match


def _linear(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, dtype=np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def mean_colour(images: list) -> np.ndarray:
    """Linear RGB mean over the images' pixels."""
    return np.mean([_linear(im[..., :3]).reshape(-1, 3).mean(0) for im in images], axis=0)


def colour_distance(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(chromaticity distance, |log lightness ratio|) of two linear RGB colours."""
    a, b = np.maximum(a, 1e-4), np.maximum(b, 1e-4)
    chroma = float(np.linalg.norm(a / a.sum() - b / b.sum()))
    return chroma, float(abs(np.log(a.mean() / b.mean())))


def features(images: list, dino) -> np.ndarray:
    """(n, 768) unit DINOv2 descriptors (mean patch token) of RGB uint8 images."""
    import torch

    from real2proc.inverse.data.objects import to_dino_input

    out = []
    for i in range(0, len(images), 32):
        batch = [np.dstack([im[..., :3], np.full(im.shape[:2], 255, np.uint8)])
                 for im in images[i : i + 32]]  # fmt: skip
        x = torch.from_numpy(np.stack([to_dino_input(b) for b in batch])).to(dino.device)
        out.append(dino(x).mean(dim=1).cpu().numpy())
    f = np.concatenate(out)
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def choose(crop_feats, crop_colour, lib_feats, lib_colours, classes: list[str], cfg: Config):
    """(index of the best library entry, per-entry (score, cosine, chroma, light),
    {class: class score}). The class is the pattern: the one whose best seed's DINOv2
    feature is closest to the crops'. Within it the seed is picked by score = cosine
    - chroma_weight * chromaticity difference - light_weight * |log brightness ratio|,
    so colour picks among a class's seeds but cannot swap a smooth wall for wood."""
    mean = crop_feats.mean(0)
    cos = lib_feats @ (mean / np.linalg.norm(mean))
    scores = []
    for c, col in zip(cos, lib_colours, strict=True):
        chroma, light = colour_distance(crop_colour, col)
        scores.append((float(c - cfg.chroma_weight * chroma - cfg.light_weight * light),
                       float(c), chroma, light))  # fmt: skip
    class_score = {}
    for c, name in zip(cos, classes, strict=True):
        class_score[name] = max(class_score.get(name, -np.inf), float(c))
    best_class = max(class_score, key=class_score.get)
    members = [i for i, name in enumerate(classes) if name == best_class]
    best = max(members, key=lambda i: scores[i][0])
    return best, scores, class_score


class Library:
    """A rendered library (``build_library``) with DINOv2 features, cached beside it."""

    def __init__(self, path: str | Path, dino):
        from PIL import Image

        self.path = Path(path)
        index = json.loads((self.path / "index.json").read_text())
        if index.get("version") != LIBRARY_VERSION:
            raise ValueError(f"{self.path}: library version {index.get('version')}")
        self.candidates = index["candidates"]
        self.entries = index["entries"]
        images = [np.asarray(Image.open(self.path / e["image"]).convert("RGB"))
                  for e in self.entries]  # fmt: skip
        self.colours = np.array([mean_colour([im]) for im in images])
        cache = self.path / "features.npz"
        if cache.exists() and np.load(cache)["features"].shape[0] == len(self.entries):
            self.features = np.load(cache)["features"]
        else:
            self.features = features(images, dino)
            np.savez(cache, features=self.features)

    def match(self, crops: list, crop_feats: np.ndarray, kind: str, room_type: str,
              cfg: Config) -> dict:  # fmt: skip
        """{"material", "seed", "score", ...} of the best entry for ``kind`` among the
        room type's candidates."""
        allowed = set(self.candidates[kind][room_type])
        idx = [i for i, e in enumerate(self.entries) if e["kind"] == kind
               and e["material"] in allowed]  # fmt: skip
        colour = mean_colour(crops)
        classes = [self.entries[i]["material"] for i in idx]
        best, scores, class_score = choose(crop_feats, colour, self.features[idx],
                                           self.colours[idx], classes, cfg)  # fmt: skip
        e = self.entries[idx[best]]
        ranked = sorted(class_score, key=class_score.get, reverse=True)
        runner = ranked[1] if len(ranked) > 1 else None
        return {
            "material": e["material"],
            "seed": e["seed"],
            "score": round(scores[best][0], 4),
            "cosine": round(scores[best][1], 4),
            "class_cosine": round(class_score[e["material"]], 4),
            "num_crops": len(crops),
            "colour": [round(float(v), 4) for v in colour],
            "next_class": None if runner is None else {
                "material": runner, "class_cosine": round(class_score[runner], 4)},
        }  # fmt: skip
