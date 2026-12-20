"""Keep placed assets inside the room's walls (numpy only).

Runs after ICP, upright frame; the room's axes are turned by ``room.yaw``. Per object:
grow guessed (unobserved) walls and shrink notches to clear its points; snap its yaw to
the room axes; push its footprint back inside (too-long assets are only flagged); slide
wall furniture back against a nearby observed wall, since scans often see only its front.
Doors and windows in openings are skipped: assembly puts those in the wall.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from real2proc.io.room import Room
from real2proc.utils import rot_z, strict_from_dict, yaw_of


@dataclass
class Config:
    enabled: bool = True
    # gap left between an asset pushed inside and the wall, metres
    clearance: float = 0.01
    # a guessed wall moves out when this percentile of an object's points lies past it,
    # to those points plus grow_margin
    grow_percentile: float = 98.0
    grow_margin: float = 0.05
    # a notch shrinks (or goes) when at least this many object points are in it
    notch_min_points: int = 20
    # snap yaw to the room's axes when within this many degrees (0: off)
    snap_yaw_deg: float = 10.0
    # slide a large asset this close to an observed wall against it (0: off) when its
    # footprint is at least back_min_size across and square to the wall within
    # back_max_angle degrees
    back_to_wall: float = 0.3
    back_min_size: float = 0.5
    back_max_angle: float = 5.0
    back_generators: list[str] = field(default_factory=lambda: [
        "bookcase", "cabinet", "cell_shelf", "large_shelf", "drawer", "desk",
        "sidetable_desk", "tv_stand", "bed", "sofa", "refrigerator", "dishwasher", "oven"])  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        return strict_from_dict(cls, d, "room")


@dataclass
class Item:
    """One placed asset: its (4, 4) asset -> upright matrix, its mesh vertices in its
    own frame (a convex hull is enough) and its object's upright points."""

    id: int
    matrix: np.ndarray
    vertices: np.ndarray
    points: np.ndarray
    generator: str = ""


def _square_offset(yaw: float, room_yaw: float) -> float:
    """Radians to add to ``yaw`` to bring it onto the nearest room axis."""
    q = np.pi / 2
    d = (yaw - room_yaw) % q
    return -d if d < q / 2 else q - d


def footprint(item: Item, matrix: np.ndarray, room: Room) -> np.ndarray:
    """(V, 2) asset vertices posed by ``matrix``, in the room's xy frame."""
    v = item.vertices @ matrix[:3, :3].T + matrix[:3, 3]
    return v[:, :2] @ room.pose()[:2, :2]


def _to_scene(dxy_room: np.ndarray, room: Room) -> np.ndarray:
    return room.pose()[:2, :2] @ dxy_room


def grow_walls(room: Room, items: list[Item], cfg: Config) -> dict[str, float]:
    """Move guessed walls out past the objects' own points; returns side -> metres
    moved. Changes ``room`` in place."""
    moved = {}
    for w in room.walls:
        if w.observed:
            continue
        axis = "xy".index(w.side[1])
        sign = 1.0 if w.side[0] == "+" else -1.0
        reach = [np.percentile(sign * (it.points[:, :2] @ room.pose()[:2, :2])[:, axis],
                               cfg.grow_percentile) for it in items if len(it.points)]  # fmt: skip
        if not reach:
            continue
        need = max(reach) + cfg.grow_margin
        if need > sign * w.position:
            moved[w.side] = round(float(need - sign * w.position), 4)
            w.position = float(sign * need)
    return moved


def shrink_notches(room: Room, items: list[Item], cfg: Config) -> dict[str, str]:
    """Shrink every notch with object points in it until it clears them (plus
    ``grow_margin``), on the side that keeps it larger, or drop it; returns corner ->
    what was done. Changes ``room`` in place."""
    pts = [it.points[:, :2] for it in items if len(it.points)]
    if not pts or not room.notches:
        return {}
    xy = np.concatenate(pts) @ room.pose()[:2, :2]
    done, keep = {}, []
    for n in room.notches:
        lo, hi = room.notch_box(n)
        inside = xy[((xy > lo) & (xy < hi)).all(axis=1)]
        if len(inside) < cfg.notch_min_points:
            keep.append(n)
            continue
        # towards the corner: the points' reach past the inner corner, per axis
        sign = np.array([1.0 if n.corner[0] == "+" else -1.0, 1.0 if n.corner[2] == "+" else -1.0])
        reach = np.percentile(sign * inside, cfg.grow_percentile, axis=0) + cfg.grow_margin
        far = np.where(sign > 0, hi, -lo)  # sign * the box corner
        left = far - reach  # what is left of the notch on that axis, moving that side
        span = sign * (np.where(sign > 0, hi, lo) - [n.x, n.y])  # the notch's sides
        options = [(left[a] * span[1 - a], a) for a in range(2) if left[a] > 0]
        if not options:
            done[n.corner] = "dropped"
            continue
        _, a = max(options)
        new = [n.x, n.y]
        new[a] = float(sign[a] * reach[a])
        n.x, n.y = new
        keep.append(n)
        done[n.corner] = f"shrunk along {'xy'[a]}"
    room.notches = keep
    return done


def _out_of_notches(room: Room, fmin, fmax, clearance: float) -> np.ndarray:
    """(2,) room-frame shift taking a footprint box out of every notch it reaches into,
    the shorter way for each."""
    shift = np.zeros(2)
    for n in room.notches:
        lo, hi = room.notch_box(n)
        a0, a1 = fmin + shift, fmax + shift
        if not ((a1 > lo + 1e-9) & (a0 < hi - 1e-9)).all():
            continue
        moves = []
        for a in range(2):
            plus = n.corner[0 if a == 0 else 2] == "+"  # the notch is at the high end
            inner = [n.x, n.y][a]
            moves.append(inner - clearance - a1[a] if plus else inner + clearance - a0[a])
        a = int(np.argmin(np.abs(moves)))
        shift[a] += moves[a]
    return shift


def fit_inside(room: Room, items: list[Item], skip: set[int], cfg: Config) -> dict[int, dict]:
    """Snap, push inside and slide back against the walls every item not in ``skip``;
    first grows guessed walls (``room`` changes in place). Returns id -> {"matrix":
    new matrix, "info": what was done}, for every item handled."""
    out = {}
    grown = grow_walls(room, [it for it in items if it.id not in skip], cfg)
    if grown:
        room.info["grown_by_placement"] = grown
    shrunk = shrink_notches(room, [it for it in items if it.id not in skip], cfg)
    if shrunk:
        room.info["notches_by_placement"] = shrunk
    lo, hi = room.lo, room.hi
    for it in items:
        if it.id in skip:
            continue
        M = np.array(it.matrix, dtype=np.float64)
        info: dict = {}

        # --- square to the walls
        turn = _square_offset(yaw_of(M), room.yaw)
        if cfg.snap_yaw_deg > 0 and 1e-6 < abs(turn) <= np.radians(cfg.snap_yaw_deg):
            fp = footprint(it, M, room)
            c = _to_scene((fp.min(0) + fp.max(0)) / 2, room)
            pivot = np.eye(4)
            pivot[:2, 3] = c
            M = pivot @ rot_z(turn, homogeneous=True) @ np.linalg.inv(pivot) @ M
            info["snapped_deg"] = round(float(np.degrees(turn)), 2)

        # --- push inside
        fp = footprint(it, M, room)
        fmin, fmax = fp.min(0), fp.max(0)
        shift = np.zeros(2)
        too_big = []
        for a in range(2):
            if fmax[a] - fmin[a] > hi[a] - lo[a] - 2 * cfg.clearance:
                too_big.append("xy"[a])
            elif fmin[a] < lo[a]:
                shift[a] = lo[a] + cfg.clearance - fmin[a]
            elif fmax[a] > hi[a]:
                shift[a] = hi[a] - cfg.clearance - fmax[a]
        if too_big:
            info["too_big"] = too_big
        out_of_notch = _out_of_notches(room, fmin + shift, fmax + shift, cfg.clearance)
        shift += out_of_notch
        if np.any(shift):
            info["pushed_in"] = round(float(np.linalg.norm(shift)), 4)
        if np.any(out_of_notch):
            info["out_of_notch"] = round(float(np.linalg.norm(out_of_notch)), 4)
        fmin, fmax = fmin + shift, fmax + shift

        # --- back against an observed wall
        size = fmax - fmin
        square = np.degrees(abs(_square_offset(yaw_of(M), room.yaw))) <= cfg.back_max_angle
        wall_kind = it.generator in cfg.back_generators
        if cfg.back_to_wall > 0 and wall_kind and square and size.max() >= cfg.back_min_size:
            best = None
            for w in room.edges():
                a, k = "xy".index(w.side[1]), room.along(w.side)
                if not w.observed or a in [("xy".index(t)) for t in too_big]:
                    continue
                if min(fmax[k], w.end) - max(fmin[k], w.start) <= 0:  # not beside it
                    continue
                gap = (w.position - fmax[a]) if w.side[0] == "+" else (fmin[a] - w.position)
                gap -= cfg.clearance
                if 1e-4 < gap <= cfg.back_to_wall and (best is None or gap < best[1]):
                    best = (w.side, gap)
            if best is not None:
                side, gap = best
                a = "xy".index(side[1])
                shift[a] += gap if side[0] == "+" else -gap
                info["against_wall"] = {"side": side, "moved": round(float(gap), 4)}

        if np.any(shift):
            M = M.copy()
            M[:2, 3] += _to_scene(shift, room)
            info["moved"] = [round(float(v), 4) for v in _to_scene(shift, room)]
        out[it.id] = {"matrix": M, "info": info}
    return out
