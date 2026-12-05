"""The room around the scan: a box with four walls, a floor and a ceiling (numpy only).

Everything is in the upright frame (metres, +z up, floor at z = 0,
``geometry.scale.upright_transform``):

1. **Points.** The scan's confident points, minus every stage B object (furniture
   fronts look like walls). What is left is mostly floor, walls and ceiling.
2. **Planes.** Sequential RANSAC (``geometry.planes``). Near-vertical planes are wall
   candidates; scans warp, so walls may lean up to ``max_wall_tilt``.
3. **Yaw.** Rooms are rectangular: the room's axes are the weighted mean wall direction
   modulo 90 degrees. With no walls, the axes of the smallest rectangle around the
   points.
4. **Walls.** Each wall candidate within ``snap_tol`` of an axis lies on one side of the
   cameras. On each side the outermost one is the wall (inner ones are furniture the
   masks missed). A side with none was not seen: its wall is put just past everything
   seen there and the cameras.
5. **Height.** A horizontal plane above the cameras is the ceiling; else
   ``default_height``, raised to clear the cameras and to reach the highest points.
6. **Type.** Infinigen's room type (it picks materials and fixtures) from the stage B
   objects: a fridge or oven makes a kitchen.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

from real2proc.geometry.planes import Plane, extract_planes
from real2proc.io.room import ROOM_TYPES, SIDES, Room, Wall


@dataclass
class Config:
    # points: keep this fraction of pixels by depth confidence, subsample to max_points
    conf_keep: float = 0.5
    max_points: int = 100_000
    # planes: a point is on a plane within plane_threshold metres; planes with fewer
    # than min_plane_frac of the points are ignored
    plane_threshold: float = 0.04
    min_plane_frac: float = 0.01
    max_planes: int = 12
    ransac_iterations: int = 500
    # a wall leans at most this far from vertical, and runs within snap_tol of the
    # room's axes; a ceiling is within max_ceiling_tilt of horizontal
    max_wall_tilt: float = 30.0
    snap_tol: float = 20.0
    max_ceiling_tilt: float = 15.0
    # a wall is at least min_wall_dist past every camera on its side
    min_wall_dist: float = 0.3
    # an unseen wall: this far past the percentile of everything seen on that side,
    # and at least camera_clearance past every camera
    unseen_percentile: float = 99.0
    unseen_margin: float = 0.3
    camera_clearance: float = 0.5
    # height without a ceiling: default_height, but at least ceiling_clearance above the
    # cameras and up to the height_percentile of the points
    default_height: float = 2.6
    ceiling_clearance: float = 0.3
    height_percentile: float = 99.0
    # room type: the first type any of whose generators was found; else default_type
    room_types: dict = field(default_factory=lambda: {"kitchen": ["refrigerator", "oven",
                             "dishwasher", "stovetop", "microwave", "toaster"]})  # fmt: skip
    default_type: str = "living-room"
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown room settings: {sorted(unknown)}")
        return cls(**d)


def _yaw_of(n: np.ndarray) -> float:
    return float(np.arctan2(n[1], n[0]))


def _tilt(n: np.ndarray) -> float:
    """Degrees between the plane and vertical (0 = a perfect wall)."""
    return float(np.degrees(np.arcsin(min(1.0, abs(n[2])))))


def _inward(p: Plane, side: str, to_room: np.ndarray) -> list[float]:
    """[nx, ny, nz, d] of a wall plane with its normal pointing into the room."""
    n, d = p.normal, p.offset
    inward = -1.0 if side[0] == "+" else 1.0  # into the room along the wall's axis
    if (to_room @ n[:2])["xy".index(side[1])] * inward < 0:
        n, d = -n, -d
    return [float(v) for v in (*n, d)]


def room_yaw(walls: list[Plane]) -> float | None:
    """Room axes from wall normals: the circular mean of 4 x direction (directions 90
    degrees apart agree), weighted by points; in [-45, 45) degrees."""
    if not walls:
        return None
    a = np.array([4 * _yaw_of(w.normal) for w in walls])
    wt = np.array([w.num_inliers for w in walls], dtype=np.float64)
    return float(np.arctan2((wt * np.sin(a)).sum(), (wt * np.cos(a)).sum()) / 4)


def footprint_yaw(xy: np.ndarray, step_deg: float = 1.0) -> float:
    """Yaw in [-45, 45) of the smallest-area rectangle around 1-99 percentile xy."""
    best, best_area = 0.0, np.inf
    for deg in np.arange(-45.0, 45.0, step_deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        q = xy @ np.array([[c, -s], [s, c]])
        lo, hi = np.percentile(q, [1, 99], axis=0)
        area = float(np.prod(hi - lo))
        if area < best_area:
            best, best_area = float(np.radians(deg)), area
    return best


def room_type(generators: list[str], cfg: Config) -> str:
    found = set(generators)
    for kind, gens in cfg.room_types.items():
        if found & set(gens):
            return kind
    return cfg.default_type


def estimate(
    points: np.ndarray,
    object_points: np.ndarray,
    cameras: np.ndarray,
    generators: list[str],
    upright: np.ndarray,
    cfg: Config,
) -> Room:
    """The room from upright-frame (P, 3) structure points (objects removed), (Q, 3)
    object points, (N, 3) camera centres and the stage B generator names."""
    if cfg.default_type not in ROOM_TYPES:
        raise ValueError(f"default_type {cfg.default_type!r} not in {ROOM_TYPES}")
    rng = np.random.default_rng(cfg.seed)
    points = np.asarray(points, dtype=np.float64)
    if len(points) > cfg.max_points:
        points = points[rng.choice(len(points), cfg.max_points, replace=False)]
    if len(points) < 100:
        raise ValueError(f"too few scene points for a room ({len(points)})")
    object_points = np.asarray(object_points, dtype=np.float64).reshape(-1, 3)
    cameras = np.asarray(cameras, dtype=np.float64)

    planes = extract_planes(
        points,
        threshold=cfg.plane_threshold,
        min_inliers=max(3, int(cfg.min_plane_frac * len(points))),
        max_planes=cfg.max_planes,
        iterations=cfg.ransac_iterations,
        seed=cfg.seed,
    )
    walls = [p for p in planes if _tilt(p.normal) <= cfg.max_wall_tilt]
    flats = [p for p in planes if _tilt(p.normal) >= 90 - cfg.max_ceiling_tilt]

    yaw = room_yaw(walls)
    yaw_source = "walls"
    if yaw is None:
        yaw, yaw_source = footprint_yaw(points[:, :2]), "footprint"
    c, s = np.cos(yaw), np.sin(yaw)
    to_room = np.array([[c, s], [-s, c]])  # scene xy -> room xy
    cams = cameras[:, :2] @ to_room.T
    seen = np.concatenate([points, object_points])[:, :2] @ to_room.T

    # --- walls: outermost snapped plane on each side of the cameras
    found: dict[str, Wall] = {}
    chosen: dict[str, dict] = {}
    candidates = []
    for p in walls:
        n = to_room @ p.normal[:2]
        axis = int(np.argmax(np.abs(n)))
        off = float(np.degrees(np.arccos(min(1.0, abs(n[axis]) / np.linalg.norm(n)))))
        pos = float((to_room @ p.centroid[:2])[axis])
        entry = {"axis": "xy"[axis], "position": round(pos, 3), "off_axis_deg": round(off, 1),
                 "tilt_deg": round(_tilt(p.normal), 1), "num_points": int(p.num_inliers)}  # fmt: skip
        candidates.append(entry)
        if off > cfg.snap_tol:
            entry["used"] = "off axis"
            continue
        if pos >= cams[:, axis].max() + cfg.min_wall_dist:
            side = "+" + "xy"[axis]
        elif pos <= cams[:, axis].min() - cfg.min_wall_dist:
            side = "-" + "xy"[axis]
        else:
            entry["used"] = "among the cameras"
            continue
        entry["side"] = side
        old = found.get(side)
        if old is None or (pos > old.position if side[0] == "+" else pos < old.position):
            found[side] = Wall(side, pos, True, int(p.num_inliers), round(_tilt(p.normal), 2),
                               _inward(p, side, to_room))  # fmt: skip
            chosen[side] = entry
    for e in candidates:
        if "side" in e:
            e["used"] = "wall" if chosen[e["side"]] is e else "inner"

    out = []
    for side in SIDES:
        if side in found:
            out.append(found[side])
            continue
        axis = "xy".index(side[1])
        sign = 1.0 if side[0] == "+" else -1.0
        q = sign * seen[:, axis]
        pos = max(np.percentile(q, cfg.unseen_percentile) + cfg.unseen_margin,
                  (sign * cams[:, axis]).max() + cfg.camera_clearance)  # fmt: skip
        out.append(Wall(side, float(sign * pos), False))

    # --- height
    top = [p for p in flats if p.centroid[2] > cameras[:, 2].max() + cfg.ceiling_clearance]
    if top:
        height, observed = float(max(p.centroid[2] for p in top)), True
    else:
        z = np.concatenate([points, object_points])[:, 2]
        height = max(
            cfg.default_height,
            cameras[:, 2].max() + cfg.ceiling_clearance,
            np.percentile(z, cfg.height_percentile),
        )
        height, observed = float(height), False

    info = {
        "yaw_source": yaw_source,
        "num_points": len(points),
        "num_object_points": len(object_points),
        "planes": candidates,
        "ceiling_planes": [round(float(p.centroid[2]), 3) for p in top],
        "generators": sorted(set(generators)),
    }
    return Room(upright, room_type(generators, cfg), float(yaw), height, observed, out, info=info)
