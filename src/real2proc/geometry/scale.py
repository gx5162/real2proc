"""Gravity and metric scale for stage A's geometry (numpy only).

VGGT gives cameras and depth in arbitrary units, in the frame of the first camera.
This module finds

- **gravity** (the world up vector): from the floor plane's normal; else from the walls
  (up is perpendicular to every wall normal); else from the cameras (phones are held
  roughly upright, so the average image-down axis points roughly down).
- **scale** (metres per model unit): every size we know in metres and can measure in
  model units gives one guess, ``metres / measured size``. Guesses are of three kinds,
  and the scale comes from the best kind there is:

  1. ``measured``: sizes you measured yourself (``--known door=2.10``, the height you
     held the phone at, ``--camera-height``);
  2. ``learned``: metric depth from MoGe-2 against VGGT's depth, over the keyframes
     (geometry/metric_depth.py; computed by run_scale.py, passed in as ratios);
  3. ``prior``: the height of objects of standard size (doors, fridges) from stage B.

  Within a kind, guesses are weighted by how tight they are and combined by a weighted
  median, so one bad guess (a door cut off by the frame) cannot drag the result. Every
  guess is kept in scale.json, and one far from the result raises a warning.

Nothing is rescaled: geometry.npz keeps model units and gets ``scale`` and ``gravity``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from real2proc.geometry import metric_depth
from real2proc.geometry.planes import Plane, extract_planes
from real2proc.geometry.unproject import load_ply, point_cloud
from real2proc.io.geometry import Geometry

VERSION = 2
JSON_NAME = "scale.json"
KINDS = ("measured", "learned", "prior")  # best first


@dataclass
class Prior:
    height: float  # metres
    std: float  # metres
    on_floor: bool = False  # the object stands on the floor (checked when a floor is found)


@dataclass
class Config:
    # scene points for plane fitting
    conf_keep: float = 0.5
    max_points: int = 100_000
    plane_threshold: float = 0.015  # inlier distance, as a fraction of the median depth
    min_plane_frac: float = 0.03  # smallest plane, as a fraction of the points
    max_planes: int = 8
    ransac_iterations: int = 300
    # gravity
    max_floor_tilt: float = 35.0  # degrees between the camera prior and a floor normal
    min_wall_angle: float = 60.0  # degrees between the camera prior and a wall normal
    # scale
    metric_depth: metric_depth.Config = field(default_factory=metric_depth.Config)
    camera_height_std: float = 0.05  # metres, of a camera height you give (--camera-height)
    objects: dict[str, Prior] = field(default_factory=dict)
    contact_tol: float = 0.1  # object bottom within this fraction of its height of the floor
    border_px: int = 3  # boxes this close to the image edge are cut off
    known_std: float = 0.01  # relative std of a size given on the command line
    # warnings
    max_wall_tilt: float = 5.0  # degrees
    max_disagreement: float = 0.15  # |log ratio|, ~15%

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        d = dict(d)
        d["objects"] = {k: Prior(**v) for k, v in (d.get("objects") or {}).items()}
        d["metric_depth"] = metric_depth.Config.from_dict(d.get("metric_depth") or {})
        return cls(**d)


@dataclass
class Cue:
    """One scale guess: something of known size, measured in model units."""

    name: str  # "camera_height", "metric_depth" or "object <id> (<generator>)"
    measured: float | None  # model units
    size: float  # metres
    std: float  # metres
    used: bool = True
    note: str = ""
    kind: str = "prior"  # "measured", "learned" or "prior" (KINDS)
    detail: dict | None = None

    @property
    def scale(self) -> float | None:
        return self.size / self.measured if self.measured and self.measured > 0 else None

    @property
    def weight(self) -> float:
        return (self.size / self.std) ** 2

    def to_dict(self) -> dict:
        r = lambda x: None if x is None else round(float(x), 6)
        return {
            "name": self.name,
            "measured": r(self.measured),
            "size": self.size,
            "std": self.std,
            "scale": r(self.scale),
            "weight": round(self.weight, 2),
            "used": bool(self.used),
            "note": self.note,
            "kind": self.kind,
            **({"detail": self.detail} if self.detail else {}),
        }


@dataclass
class Gravity:
    up: np.ndarray  # (3,) unit, world frame
    source: str  # "floor", "walls" or "camera"
    prior: np.ndarray  # (3,) the camera-based guess
    floor: Plane | None  # normal = up
    ceiling: Plane | None
    planes: list[tuple[Plane, str]]  # every plane found, with its kind

    @property
    def floor_height(self) -> float | None:
        return None if self.floor is None else float(self.floor.offset)

    @property
    def wall_tilt(self) -> float | None:
        """Median angle (degrees) by which the walls lean under this gravity: near 0 for
        a consistent reconstruction; large when it is warped or gravity is wrong."""
        tilts = [abs(90.0 - _angle(p.normal, self.up)) for p, k in self.planes if k == "wall"]
        return float(np.median(tilts)) if tilts else None


@dataclass
class Result:
    gravity: Gravity
    cues: list[Cue]
    scale: float | None  # None if no cue and no manual scale
    source: str  # "estimate", "manual" or "none"
    disagreement: float | None  # max |log(cue scale / scale)| over the used cues
    unit: float  # median scene depth, model units

    def warnings(self, max_wall_tilt: float, max_disagreement: float) -> list[str]:
        out = []
        tilt = self.gravity.wall_tilt
        if tilt is not None and tilt > max_wall_tilt:
            out.append(
                f"walls lean by {tilt:.0f} deg (median) under this gravity: the "
                "reconstruction is warped or gravity is off. Scans that walk around the "
                "room (not turn in place) reconstruct better."
            )
        if self.disagreement is not None and self.disagreement > max_disagreement:
            off = [
                f"{c.name} ({100 * (c.scale / self.scale - 1):+.0f}%)"
                for c in self.cues
                if c.used and c.scale and abs(np.log(c.scale / self.scale)) > max_disagreement
            ]
            out.append(
                f"scale cues disagree: {', '.join(off)}. Measure one object and pass "
                "--known <generator or id>=<metres>."
            )
        return out

    def to_dict(self) -> dict:
        g = self.gravity
        return {
            "version": VERSION,
            "scale": self.scale,
            "scale_source": self.source,
            "disagreement": None if self.disagreement is None else round(self.disagreement, 4),
            "units": "planes and measured sizes are in model units; scale = metres / unit",
            "gravity": g.up.round(6).tolist(),
            "gravity_source": g.source,
            "gravity_prior": g.prior.round(6).tolist(),
            "prior_angle_deg": round(_angle(g.up, g.prior), 2),
            "wall_tilt_deg": None if g.wall_tilt is None else round(g.wall_tilt, 2),
            "floor": None if g.floor is None else g.floor.to_dict(),
            "ceiling": None if g.ceiling is None else g.ceiling.to_dict(),
            "planes": [{"kind": k, **p.to_dict()} for p, k in g.planes],
            "median_depth": round(self.unit, 6),
            "cues": [c.to_dict() for c in self.cues],
        }


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


# --- gravity --------------------------------------------------------------------------


def camera_up(geom: Geometry) -> np.ndarray:
    """Rough world up: minus the mean image-down axis (camera +y) of all cameras."""
    down = geom.extrinsics[:, 1, :3].astype(np.float64)  # row 1 of R = camera y in world
    return -_unit(down.mean(axis=0))


def scene_points(geom: Geometry, keep: float, max_points: int, seed: int = 0):
    """Confident scene points (model units), at most ``max_points``, and the median
    depth of the confident pixels (the scene's size, used for thresholds)."""
    pts, _ = point_cloud(geom, keep=keep, metric=False)
    valid = np.isfinite(geom.depth) & (geom.depth > 0)
    unit = float(np.median(geom.depth[valid]))
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(seed).choice(len(pts), max_points, replace=False)]
    return pts.astype(np.float64), unit


def estimate_gravity(geom: Geometry, points: np.ndarray, unit: float, cfg: Config) -> Gravity:
    prior = camera_up(geom)
    planes = extract_planes(
        points,
        threshold=cfg.plane_threshold * unit,
        min_inliers=max(3, int(cfg.min_plane_frac * len(points))),
        max_planes=cfg.max_planes,
        iterations=cfg.ransac_iterations,
    )
    cam_h = float(np.median(geom.camera_centers() @ prior))

    horizontal, walls, labeled = [], [], []
    for p in planes:
        if p.normal @ prior < 0:
            p = p.flipped()
        tilt = _angle(p.normal, prior)
        if tilt < cfg.max_floor_tilt:
            horizontal.append(p)
        elif tilt > cfg.min_wall_angle:
            walls.append(p)
            labeled.append((p, "wall"))
            continue
        else:
            labeled.append((p, "other"))
    below = [p for p in horizontal if p.centroid @ prior < cam_h]
    above = [p for p in horizontal if p.centroid @ prior > cam_h]
    floor = min(below, key=lambda p: p.centroid @ prior) if below else None
    ceiling = max(above, key=lambda p: p.centroid @ prior) if above else None
    for p in horizontal:
        kind = "floor" if p is floor else "ceiling" if p is ceiling else "horizontal"
        labeled.append((p, kind))

    if floor is not None:
        return Gravity(floor.normal, "floor", prior, floor, ceiling, labeled)
    up = _up_from_walls(walls, prior)
    if up is not None and _angle(up, prior) < cfg.max_floor_tilt:
        return Gravity(up, "walls", prior, None, ceiling, labeled)
    return Gravity(prior, "camera", prior, None, ceiling, labeled)


def _up_from_walls(walls: list[Plane], prior: np.ndarray) -> np.ndarray | None:
    """Up is perpendicular to every wall normal. Two walls at an angle fix it; parallel
    walls only fix it up to a rotation about their normal, so the prior fills in."""
    if not walls:
        return None
    normals = np.array([w.normal for w in walls])
    weights = np.array([w.num_inliers for w in walls], dtype=np.float64)
    cross = max(
        (np.linalg.norm(np.cross(a, b)) for i, a in enumerate(normals) for b in normals[i + 1 :]),
        default=0.0,
    )
    if cross > np.sin(np.radians(20)):
        m = (normals * weights[:, None]).T @ normals
        up = np.linalg.eigh(m)[1][:, 0]  # smallest eigenvalue
    else:
        n = normals[np.argmax(weights)]
        up = prior - (prior @ n) * n
    return _unit(up if up @ prior > 0 else -up)


# --- scale ----------------------------------------------------------------------------


def camera_height_cue(geom: Geometry, gravity: Gravity, height: float, std: float) -> Cue:
    """The height you held the camera at (metres) against the cameras' median height
    above the floor."""
    if gravity.floor is None:
        return Cue("camera_height", None, height, std, False, "no floor found", "measured")
    h = float(np.median(geom.camera_centers() @ gravity.up)) - gravity.floor_height
    ok = h > 0
    note = "" if ok else "floor above cameras"
    return Cue("camera_height", h, height, std, ok, note, "measured")


def metric_cue(ratios: np.ndarray, unit: float) -> Cue:
    """The keyframes' metric depth guesses (metric_depth.frame_ratios) as one cue: the
    median scene depth, ``unit`` model units, is their median times that in metres."""
    r = np.asarray(ratios, dtype=np.float64)
    good = np.isfinite(r)
    detail = {"frames": int(good.sum()), "of": len(r)}
    if not good.any():
        return Cue("metric_depth", None, 1.0, 1.0, False, "no keyframe", "learned", detail)
    s = float(np.median(r[good]))
    rel = metric_depth.spread(r) if good.sum() >= 4 else 0.1
    detail |= {"frame_spread": round(rel, 4), "ratios": [round(float(x), 5) for x in r]}
    size = s * unit
    # the error of a median of n guesses: ~1.25 std / sqrt(n)
    std = max(1.25 * rel / np.sqrt(good.sum()), 0.005) * size
    return Cue("metric_depth", unit, size, std, True, "", "learned", detail)


def parse_known(items: list[str]) -> dict[str, float]:
    """``["door=2.1", "4=0.9"]`` -> {"door": 2.1, "4": 0.9}: object heights in metres, by
    generator name or object id."""
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--known {item!r}: expected <generator or id>=<metres>")
        out[key.strip()] = float(value)
        if out[key.strip()] <= 0:
            raise ValueError(f"--known {item!r}: height must be positive")
    return out


def object_cues(
    scene_dir: Path, instances, image_size, gravity: Gravity, cfg: Config, known: dict
) -> list[Cue]:
    """One cue per object with a prior (configs/scale.yaml) or a known height: its
    height along gravity, from its stage B point cloud."""
    known_used = set()
    cues = []
    h_img = image_size[0]
    for obj in instances.objects:
        prior = cfg.objects.get(obj.generator)
        key = str(obj.id) if str(obj.id) in known else obj.generator
        if key in known:
            known_used.add(key)
            size = known[key]
            prior = Prior(size, cfg.known_std * size, prior.on_floor if prior else False)
        kind = "measured" if key in known else "prior"
        if prior is None:
            continue
        name = f"object {obj.id} ({obj.generator})"
        if not obj.points or obj.num_points < 50:
            cues.append(Cue(name, None, prior.height, prior.std, False, "no points", kind))
            continue
        pts, _ = load_ply(scene_dir / obj.points)
        h = pts.astype(np.float64) @ gravity.up
        bottom, top = np.percentile(h, [1, 99])
        top_seen = any(k.box[1] > cfg.border_px for k in obj.keyframes)
        bottom_seen = any(k.box[3] < h_img - 1 - cfg.border_px for k in obj.keyframes)
        floor = gravity.floor_height
        if prior.on_floor and floor is not None:
            measured = top - floor
            ok = abs(bottom - floor) <= cfg.contact_tol * measured
            note = "" if ok else "bottom not on the floor (cut off or occluded)"
        else:
            measured = top - bottom
            ok = bottom_seen
            note = "" if ok else "bottom cut off by the image edge in every keyframe"
        if ok and not top_seen:
            ok, note = False, "top cut off by the image edge in every keyframe"
        cues.append(Cue(name, float(measured), prior.height, prior.std, ok, note, kind))
    unused = set(known) - known_used
    if unused:
        ids = sorted(
            {o.generator for o in instances.objects} | {str(o.id) for o in instances.objects}
        )
        raise ValueError(f"--known {sorted(unused)}: no such object; objects: {ids}")
    return cues


def combine(cues: list[Cue]) -> float | None:
    """Weighted median of the scales of the used cues of the best kind there is
    (KINDS: measured, then learned, then prior)."""
    used = [c for c in cues if c.used and c.scale is not None]
    for kind in KINDS:
        best = [c for c in used if c.kind == kind]
        if best:
            x = np.array([c.scale for c in best])
            return _weighted_median(x, np.array([c.weight for c in best]))
    return None


def disagreement(cues: list[Cue], scale: float) -> float | None:
    """Largest |log(cue scale / scale)| over the used cues: 0.2 = one cue ~20% off."""
    used = [c.scale for c in cues if c.used and c.scale is not None]
    return float(np.abs(np.log(np.array(used) / scale)).max()) if used else None


def _weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    order = np.argsort(x)
    cum = np.cumsum(w[order])
    return float(x[order][np.searchsorted(cum, 0.5 * cum[-1])])


def estimate(
    geom: Geometry,
    cfg: Config,
    scene_dir: Path | None = None,
    instances=None,
    known: dict | None = None,
    camera_height: float | None = None,
    manual_scale: float | None = None,
    metric_ratios: np.ndarray | None = None,
) -> Result:
    """Gravity and scale for one scene. ``instances`` (stage B) adds object cues;
    ``known`` maps generator names or object ids to measured heights in metres;
    ``camera_height`` is the height you held the camera at; ``metric_ratios`` are the
    keyframes' metric depth guesses (metric_depth.frame_ratios)."""
    known = known or {}
    if known and instances is None:
        raise ValueError("--known needs stage B's instances.json in the scene")
    points, unit = scene_points(geom, cfg.conf_keep, cfg.max_points)
    gravity = estimate_gravity(geom, points, unit, cfg)
    cues = []
    if camera_height is not None:
        cues.append(camera_height_cue(geom, gravity, camera_height, cfg.camera_height_std))
    if metric_ratios is not None:
        cues.append(metric_cue(metric_ratios, unit))
    if instances is not None:
        cues += object_cues(Path(scene_dir), instances, geom.image_size, gravity, cfg, known)
    scale = combine(cues)
    source = "estimate" if scale is not None else "none"
    if manual_scale is not None:
        scale, source = float(manual_scale), "manual"
    spread = None if scale is None else disagreement(cues, scale)
    return Result(gravity, cues, scale, source, spread, unit)


def upright_transform(up: np.ndarray, floor_height: float | None, scale: float) -> np.ndarray:
    """(4, 4) world -> upright metric frame: +z up, floor at z = 0 (if known), x along
    the first camera's viewing direction projected on the floor, units in metres."""
    z = _unit(np.asarray(up, dtype=np.float64))
    fwd = np.array([0.0, 0.0, 1.0]) - z[2] * z  # first camera's z axis is world z
    if np.linalg.norm(fwd) < 1e-6:
        fwd = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x = _unit(fwd)
    T = np.eye(4)
    T[:3, :3] = scale * np.stack([x, np.cross(z, x), z])
    T[2, 3] = -scale * (floor_height or 0.0)
    return T


def scene_upright(scene_dir: str | Path) -> tuple[np.ndarray, bool]:
    """(geometry world -> upright frame, whether the floor is known) from run_scale.py's
    outputs: gravity and scale in geometry.npz, the floor in scale.json. Raises
    FileNotFoundError if run_scale.py has not run."""
    import json

    scene_dir = Path(scene_dir)
    geom = Geometry.load(scene_dir / "geometry.npz")
    if geom.gravity is None or not (scene_dir / JSON_NAME).exists():
        raise FileNotFoundError(f"{scene_dir}: no gravity / scale yet; run scripts/run_scale.py")
    floor = json.loads((scene_dir / JSON_NAME).read_text()).get("floor")
    up = geom.gravity.astype(np.float64)
    floor_height = float(np.asarray(floor["centroid"]) @ up) if floor else None
    return upright_transform(up, floor_height, geom.scale), floor is not None
