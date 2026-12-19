"""The room around the scan: a box with four walls, a floor and a ceiling, with its empty
corners cut out (numpy + scipy + shapely).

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
6. **Notches.** A box around a scan that turns a corner (an L-shaped room, a hallway
   off one side) is mostly empty floor the video never saw. Everything seen (the
   points, the objects and the camera path) is marked on a grid, grown by
   ``notch_margin`` (and the camera path by ``camera_clearance``); at each corner of the
   box the largest empty rectangle from that corner is cut out when both its sides are
   at least ``min_notch``. Larger first; one is kept only while the room stays one
   piece, nowhere narrower than ``min_width``. The cuts' walls are not seen: like the
   box's unseen walls, they close the room just past what was seen.
7. **Type.** Infinigen's room type (it picks materials and fixtures) from the stage B
   objects: a fridge or oven makes a kitchen.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

from real2proc.geometry.planes import Plane, extract_planes
from real2proc.io.room import CORNERS, ROOM_TYPES, SIDES, Notch, Room, Wall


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
    # notches (empty corners cut from the box): a grid of notch_cell metres, a cell seen
    # with at least notch_min_points points in it; a notch is notch_margin clear of
    # everything seen, at least min_notch on both sides, and leaves the room nowhere
    # narrower than min_width
    notches: bool = True
    notch_cell: float = 0.1
    notch_min_points: int = 2
    notch_margin: float = 0.3
    min_notch: float = 1.0
    min_width: float = 1.0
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


def _corner_notch(seen: np.ndarray, room: Room, corner: str, cfg: Config) -> Notch | None:
    """The largest rectangle from the box corner ``corner`` with no seen cell in it
    (``seen``: (X, Y) bool on the room's grid from lo, ``notch_cell`` metres); None when
    it is less than ``min_notch`` on either side."""
    flip = [corner[0] == "+", corner[2] == "+"]
    g = seen[::-1] if flip[0] else seen
    g = g[:, ::-1] if flip[1] else g
    # per column (x from the corner): empty cells from the corner along y
    hit = g.any(axis=1)
    free = np.where(hit, g.argmax(axis=1), g.shape[1])
    # a rectangle w columns wide is as tall as the lowest of its columns
    height = np.minimum.accumulate(free)
    width = np.arange(1, len(height) + 1)
    k = int(np.argmax(width * height))
    # the grid runs from lo: on the far side of the box its last cell is cut short
    cells = np.array([width[k], height[k]])
    inner = room.lo + np.where(flip, np.array(seen.shape) - cells, cells) * cfg.notch_cell
    w, h = np.abs(np.where(flip, room.hi, room.lo) - inner)
    if min(w, h) < cfg.min_notch or not ((room.lo < inner) & (inner < room.hi)).all():
        return None
    return Notch(corner, float(inner[0]), float(inner[1]))


def _valid(room: Room, cfg: Config) -> bool:
    """A simple outline, nowhere narrower than ``min_width``: shrunk by half of it and
    grown back, it is one piece and the same polygon (a narrow neck splits it, a narrow
    strip is lost)."""
    import shapely

    poly = shapely.Polygon(room.outline())
    if not poly.is_valid:
        return False
    core = poly.buffer(-cfg.min_width / 2 + 1e-6, join_style="mitre")
    if not isinstance(core, shapely.Polygon) or core.is_empty:
        return False
    back = core.buffer(cfg.min_width / 2 - 1e-6, join_style="mitre")
    return poly.difference(back).area < 1e-4


def find_notches(room: Room, seen_xy: np.ndarray, camera_xy: np.ndarray, cfg: Config):
    """Cut the empty corners from ``room``'s box (in place): ``seen_xy`` (P, 2) and the
    camera path ``camera_xy`` (N, 2), room frame. Returns info per corner."""
    from scipy import ndimage

    c = cfg.notch_cell
    shape = np.maximum(np.ceil(room.size / c).astype(int), 1)

    def grid(xy):
        idx = np.floor((xy - room.lo) / c).astype(int)
        ok = ((idx >= 0) & (idx < shape)).all(axis=1)
        counts = np.zeros(shape, int)
        np.add.at(counts, tuple(idx[ok].T), 1)
        return counts

    def grow(mask, metres):
        r = int(np.ceil(metres / c))
        yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
        return ndimage.binary_dilation(mask, structure=xx**2 + yy**2 <= r * r) if r else mask

    # the camera path: every keyframe and the line between consecutive ones
    if len(camera_xy) > 1:
        t = np.linspace(0, 1, 20)[:, None, None]
        camera_xy = (camera_xy[:-1] + t * (camera_xy[1:] - camera_xy[:-1])).reshape(-1, 2)
    seen = grow(grid(seen_xy) >= cfg.notch_min_points, cfg.notch_margin)
    seen |= grow(grid(camera_xy) > 0, cfg.camera_clearance)

    found = [n for n in (_corner_notch(seen, room, k, cfg) for k in CORNERS) if n is not None]
    area = {n.corner: float(np.prod(np.abs(np.subtract(room.notch_box(n)[1],
                                                       room.notch_box(n)[0])))) for n in found}  # fmt: skip
    info = {}
    for n in sorted(found, key=lambda n: -area[n.corner]):
        room.notches.append(n)
        if _valid(room, cfg):
            info[n.corner] = {
                "x": round(n.x, 3),
                "y": round(n.y, 3),
                "area": round(area[n.corner], 2),
            }
        else:
            room.notches.pop()
            info[n.corner] = "left out: the room would be split or too narrow"
    return info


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
    room = Room(upright, room_type(generators, cfg), float(yaw), height, observed, out, info=info)
    if cfg.notches:
        info["notches"] = find_notches(room, seen, cams, cfg)
    return room
