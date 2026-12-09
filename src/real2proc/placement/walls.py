"""Keep placed assets inside the room's walls (numpy only).

Runs after every asset is fitted (``placement.icp``), with the room from run_room.py
(``io.room``). Everything is in the upright frame; the room's own axes are its frame
turned by ``room.yaw``. Per object, in this order:

1. **Grow guessed walls.** A wall the scan never saw was put just past everything
   seen (``room.layout``), so it is weak evidence: if an object's own points lie
   beyond it, the room is too small and that wall moves out to them (plus
   ``grow_margin``). Observed walls never move.
2. **Square to the walls** (``snap_yaw_deg``): furniture stands square to the walls,
   so a yaw within that many degrees of the room's axes is snapped to them, turning
   the asset about its footprint's centre.
3. **Push inside.** Where the asset's footprint (its mesh at the fitted pose) sticks
   out past a wall's inside face, it slides straight back in, by the overhang plus
   ``clearance``. Yaw, size and height stay. An asset longer than the room along an
   axis cannot fit: it is flagged and left where it is.
4. **Back against the wall** (``back_to_wall``): wall furniture (``back_generators``:
   shelves, cabinets, desks, beds..., not chairs or tables) at least ``back_min_size``
   across, square to an observed wall and within that distance of it, slides until it
   touches. Scans often see only the front of a
   desk or a cabinet, so its depth, and with it its back, is a guess.

Doors and windows in openings are skipped: assembly puts those in the wall.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

from real2proc.io.room import Room


@dataclass
class Config:
    enabled: bool = True
    # gap left between an asset pushed inside and the wall, metres
    clearance: float = 0.01
    # a guessed wall moves out when this percentile of an object's points lies past it,
    # to those points plus grow_margin
    grow_percentile: float = 98.0
    grow_margin: float = 0.05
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
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown room settings: {sorted(unknown)}")
        return cls(**d)


@dataclass
class Item:
    """One placed asset: its (4, 4) asset -> upright matrix, its mesh vertices in its
    own frame (a convex hull is enough) and its object's upright points."""

    id: int
    matrix: np.ndarray
    vertices: np.ndarray
    points: np.ndarray
    generator: str = ""


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T


def _yaw(matrix: np.ndarray) -> float:
    """Yaw of the asset's x axis in the upright frame (R_z(yaw) @ diag(scale))."""
    return float(np.arctan2(matrix[1, 0], matrix[0, 0]))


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


def fit_inside(room: Room, items: list[Item], skip: set[int], cfg: Config) -> dict[int, dict]:
    """Snap, push inside and slide back against the walls every item not in ``skip``;
    first grows guessed walls (``room`` changes in place). Returns id -> {"matrix":
    new matrix, "info": what was done}, for every item handled."""
    out = {}
    if not cfg.enabled:
        return out
    grown = grow_walls(room, [it for it in items if it.id not in skip], cfg)
    if grown:
        room.info["grown_by_placement"] = grown
    lo, hi = room.lo, room.hi
    for it in items:
        if it.id in skip:
            continue
        M = np.array(it.matrix, dtype=np.float64)
        info: dict = {}

        # --- square to the walls
        turn = _square_offset(_yaw(M), room.yaw)
        if cfg.snap_yaw_deg > 0 and 1e-6 < abs(turn) <= np.radians(cfg.snap_yaw_deg):
            fp = footprint(it, M, room)
            c = _to_scene((fp.min(0) + fp.max(0)) / 2, room)
            pivot = np.eye(4)
            pivot[:2, 3] = c
            M = pivot @ _rz(turn) @ np.linalg.inv(pivot) @ M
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
        if np.any(shift):
            info["pushed_in"] = round(float(np.linalg.norm(shift)), 4)
        fmin, fmax = fmin + shift, fmax + shift

        # --- back against an observed wall
        size = fmax - fmin
        square = np.degrees(abs(_square_offset(_yaw(M), room.yaw))) <= cfg.back_max_angle
        wall_kind = it.generator in cfg.back_generators
        if cfg.back_to_wall > 0 and wall_kind and square and size.max() >= cfg.back_min_size:
            best = None
            for w in room.walls:
                a = "xy".index(w.side[1])
                if not w.observed or a in [("xy".index(t)) for t in too_big]:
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
