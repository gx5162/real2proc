"""Room stage output: the room's walls, height and type (``<scene>/room.json``). numpy only.

    {
      "version": 1,
      "units": "metres; +z up; floor at z = 0",
      "upright": [[...4x4...]],       # geometry.npz world (model units) -> this frame
      "room_type": "living-room",     # Infinigen room type: picks materials and fixtures
      "yaw_deg": 44.6,                # the room's x axis, turned from the scene's x
      "lo": [-0.5, -4.9], "hi": [4.9, 1.7],   # inside of the walls, room frame (x, y)
      "notches": [                    # empty corners cut from the box (room/layout.py)
        {"corner": "-x+y", "x": 1.8, "y": 0.4}
      ],
      "height": 2.6, "height_observed": false,
      "walls": [
        {"side": "+x", "position": 4.9, "observed": true, "num_points": 14612,
         "tilt_deg": 12.5, "plane": [0.7, -0.68, 0.2, -3.1]},
        {"side": "-x", "position": -0.5, "observed": false, "num_points": 0,
         "tilt_deg": null, "plane": null},
        ...
      ],
      "openings": [                   # doors and windows in the walls (room/openings.py)
        {"object_id": 4, "kind": "door", "side": "-y", "start": 0.8, "end": 1.7,
         "bottom": 0.0, "top": 2.05, "num_views": 12, "wall_dist": 0.03,
         "position": -4.9}
      ],
      "materials": {                  # picked from the video (room/materials.py)
        "wall": {"material": "infinigen.assets.materials.ceramic.plaster.Plaster",
                 "seed": 5, "score": 0.71, ...},
        "floor": {...}
      },
      "info": {...}                   # how each value was found (room/layout.py)
    }

The room is one polygon with square corners: in the room frame (the scene frame
turned by ``yaw`` about z), a box spanning ``lo``..``hi`` in x and y, minus a rectangle
at any of its corners that the scan found empty (``notches``: an L-shaped room has one),
and 0..``height`` in z. ``observed`` walls were fitted to the scan; the others close the
room around everything that was seen. A notch spans from its box corner (``corner``:
"-x-y" is the corner at lo) to its inner corner (``x``, ``y``). Its two sides are walls
too, never seen; ``edges()`` lists every wall of the outline.

A wall's ``plane`` is the plane fitted to the scan, ``[nx, ny, nz, d]`` with the unit
normal pointing into the room (``n . p = d`` on it), in the scene frame; scans warp,
so it may lean and turn a little from the box's wall. An opening spans ``start``..``end``
along its wall (the room-frame y of an x wall, the x of a y wall) and ``bottom``..``top``
in z; ``object_id`` is its stage B object. ``position`` is where its wall's inside face
is (room-frame x of an x wall, y of a y wall): a notch's wall faces the same way as a box
wall but stands elsewhere; missing, the box wall on ``side``.

``floor_plan`` turns it into an Infinigen floor plan (``PredefinedFloorPlanSolver``),
the input Infinigen builds walls, floor and ceiling from.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

VERSION = 1
JSON_NAME = "room.json"
UNITS = "metres; +z up; floor at z = 0"
SIDES = ("-x", "+x", "-y", "+y")
CORNERS = ("-x-y", "+x-y", "+x+y", "-x+y")  # counter-clockwise from lo
OPENING_KINDS = ("door", "window")
ROOM_TYPES = ("living-room", "kitchen", "bedroom", "bathroom", "dining-room")


@dataclass
class Wall:
    side: str  # one of SIDES, in the room frame
    position: float  # x (or y) of the wall's inside face, room frame
    observed: bool
    num_points: int = 0
    tilt_deg: float | None = None  # lean of the fitted plane from vertical
    plane: list[float] | None = None  # fitted [nx, ny, nz, d], normal into the room


@dataclass
class Opening:
    object_id: int  # stage B object
    kind: str  # one of OPENING_KINDS
    side: str  # its wall
    start: float  # along the wall: room-frame y for an x wall, x for a y wall
    end: float
    bottom: float  # z
    top: float
    num_views: int = 0  # keyframes it was measured in
    wall_dist: float | None = None  # median distance of its points in front of the wall
    position: float | None = None  # its wall's inside face; None: the box wall on side

    def __post_init__(self):
        if self.kind not in OPENING_KINDS or self.side not in SIDES:
            raise ValueError(f"opening {self.object_id}: kind {self.kind!r}, side {self.side!r}")
        if not (self.start < self.end and self.bottom < self.top):
            raise ValueError(f"opening {self.object_id}: empty extent")

    @property
    def width(self) -> float:
        return self.end - self.start

    @property
    def height(self) -> float:
        return self.top - self.bottom


@dataclass
class Notch:
    """An empty corner cut from the room's box: the rectangle from the box corner
    ``corner`` (one of CORNERS) to the inner corner (``x``, ``y``), room frame."""

    corner: str
    x: float
    y: float

    def __post_init__(self):
        if self.corner not in CORNERS:
            raise ValueError(f"notch corner {self.corner!r} not in {CORNERS}")


@dataclass(frozen=True)
class Edge:
    """One wall of the room's outline: its inside face is at ``position`` (room-frame x
    of an x wall, y of a y wall) and spans ``start``..``end`` along it. ``side`` is the
    way it faces as in SIDES (a "+x" wall bounds the room towards +x). ``box`` walls
    are (part of) the box wall on ``side``; the others are a notch's. ``convex``: is
    the outline's corner at (start, end) convex (else a notch's inner corner)."""

    side: str
    position: float
    start: float
    end: float
    observed: bool
    box: bool
    convex: tuple[bool, bool]

    @property
    def length(self) -> float:
        return self.end - self.start


@dataclass
class Room:
    upright: np.ndarray  # (4, 4) geometry world (model units) -> scene frame (metres)
    room_type: str
    yaw: float  # radians
    height: float
    height_observed: bool
    walls: list[Wall]
    openings: list[Opening] = field(default_factory=list)
    notches: list[Notch] = field(default_factory=list)
    # surface ("wall", "floor", "ceiling") -> {"material": Infinigen class path,
    # "seed": int, "score": ..} picked from the video (room/materials.py); a surface
    # missing here gets Infinigen's own random pick for the room type
    materials: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.upright = np.asarray(self.upright, dtype=np.float64)
        sides = sorted(w.side for w in self.walls)
        if sides != sorted(SIDES):
            raise ValueError(f"room needs one wall per side {SIDES}, got {sides}")
        if self.room_type not in ROOM_TYPES:
            raise ValueError(f"room type {self.room_type!r} not in {ROOM_TYPES}")
        if not (self.size > 0).all() or not self.height > 0:
            raise ValueError(f"empty room: size {self.size}, height {self.height}")
        corners = [n.corner for n in self.notches]
        if len(set(corners)) != len(corners):
            raise ValueError(f"two notches at one corner: {corners}")
        for n in self.notches:
            if not ((self.lo < [n.x, n.y]) & ([n.x, n.y] < self.hi)).all():
                raise ValueError(f"notch {n.corner}: inner corner {n.x, n.y} not inside the box")

    def along(self, side: str) -> int:
        """Room-frame axis (0 = x, 1 = y) that runs along the wall on ``side``."""
        return 1 if side[1] == "x" else 0

    def wall(self, side: str) -> Wall:
        return next(w for w in self.walls if w.side == side)

    @property
    def lo(self) -> np.ndarray:
        return np.array([self.wall("-x").position, self.wall("-y").position])

    @property
    def hi(self) -> np.ndarray:
        return np.array([self.wall("+x").position, self.wall("+y").position])

    @property
    def size(self) -> np.ndarray:
        """(width along the room's x, depth along its y), metres."""
        return self.hi - self.lo

    def pose(self) -> np.ndarray:
        """(4, 4) room frame -> scene frame: a turn by ``yaw`` about z."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        T = np.eye(4)
        T[:2, :2] = [[c, -s], [s, c]]
        return T

    def corners(self) -> np.ndarray:
        """(4, 2) corners of the box in the scene frame, counter-clockwise."""
        (x0, y0), (x1, y1) = self.lo, self.hi
        xy = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        return xy @ self.pose()[:2, :2].T

    def notch_box(self, n: Notch) -> tuple[np.ndarray, np.ndarray]:
        """(lo (2,), hi (2,)) of a notch's rectangle, room frame."""
        far = np.array([self.lo[0] if n.corner[0] == "-" else self.hi[0],
                        self.lo[1] if n.corner[2] == "-" else self.hi[1]])  # fmt: skip
        inner = np.array([n.x, n.y])
        return np.minimum(far, inner), np.maximum(far, inner)

    def outline(self) -> np.ndarray:
        """(V, 2) floor outline in the room frame, counter-clockwise from the box corner
        at lo: the box with each notch's corner cut out (three corners for one)."""
        (x0, y0), (x1, y1) = self.lo, self.hi
        notch = {n.corner: n for n in self.notches}
        out = []
        for k, (corner, (cx, cy)) in enumerate(zip(CORNERS, [(x0, y0), (x1, y0), (x1, y1),
                                                             (x0, y1)])):  # fmt: skip
            n = notch.get(corner)
            if n is None:
                out.append((cx, cy))
            elif k % 2 == 0:  # arriving along an x wall (constant x), leaving along a y wall
                out += [(cx, n.y), (n.x, n.y), (n.x, cy)]
            else:
                out += [(n.x, cy), (n.x, n.y), (cx, n.y)]
        return np.array(out, dtype=np.float64)

    def edges(self) -> list[Edge]:
        """Every wall of the outline, counter-clockwise (``outline()``'s order)."""
        v = self.outline()
        n = len(v)
        d = np.roll(v, -1, axis=0) - v  # edge i runs from v[i] to v[i + 1]
        # a left turn is a convex corner (the outline runs counter-clockwise)
        turn = d[:, 0] * np.roll(d, -1, axis=0)[:, 1] - d[:, 1] * np.roll(d, -1, axis=0)[:, 0]
        convex_at = turn > 0  # at v[i + 1]
        out = []
        for i in range(n):
            a, b = v[i], v[(i + 1) % n]
            horizontal = abs(d[i, 1]) < 1e-12  # along x: a y wall
            if horizontal:
                side, position, along = ("-y" if d[i, 0] > 0 else "+y"), a[1], (a[0], b[0])
            else:
                side, position, along = ("+x" if d[i, 1] > 0 else "-x"), a[0], (a[1], b[1])
            ends = (convex_at[i - 1], convex_at[i])  # at a, at b
            if along[0] > along[1]:
                along, ends = along[::-1], ends[::-1]
            wall = self.wall(side)
            box = abs(position - wall.position) < 1e-9
            out.append(Edge(side, float(position), float(along[0]), float(along[1]),
                            box and wall.observed, box, (bool(ends[0]), bool(ends[1]))))  # fmt: skip
        return out

    def opening_position(self, o: Opening) -> float:
        """Where an opening's wall's inside face is (``Opening.position``)."""
        return self.wall(o.side).position if o.position is None else o.position

    def edge_of(self, o: Opening) -> Edge | None:
        """The wall an opening is in: the edge facing its way at its position that
        overlaps it most; None if none does."""
        pos = self.opening_position(o)
        best, best_overlap = None, 0.0
        for e in self.edges():
            if e.side != o.side or abs(e.position - pos) > 1e-6:
                continue
            overlap = min(e.end, o.end) - max(e.start, o.start)
            if overlap > best_overlap:
                best, best_overlap = e, overlap
        return best

    def contains(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """(P,) bool: scene-frame points (P, 2 or 3) inside the walls, ``margin`` in."""
        xy = np.asarray(points, dtype=np.float64)[:, :2] @ self.pose()[:2, :2]
        inside = ((xy >= self.lo + margin) & (xy <= self.hi - margin)).all(axis=1)
        for n in self.notches:
            lo, hi = self.notch_box(n)
            inside &= ~((xy > lo - margin) & (xy < hi + margin)).all(axis=1)
        return inside

    def floor_plan(self, wall_thickness: float) -> dict:
        """Infinigen floor plan (``PredefinedFloorPlanSolver``) in the room frame.

        Infinigen centres each wall on the plan's outline and raises the floor by half
        a wall, so the outline is this room grown by half a wall on every side; built,
        it must be moved down by ``wall_thickness / 2`` and given a wall height of
        ``height + wall_thickness`` (``assembly.room``)."""
        import shapely

        shape = shapely.Polygon(self.outline()).buffer(wall_thickness / 2, join_style="mitre")
        return {"rooms": {f"{self.room_type}_0/0": {"shape": shape}}}

    def to_dict(self) -> dict:
        return {
            "version": VERSION,
            "units": UNITS,
            "upright": [[round(float(v), 8) for v in row] for row in self.upright],
            "room_type": self.room_type,
            "yaw_deg": round(float(np.degrees(self.yaw)), 4),
            "lo": [round(float(v), 4) for v in self.lo],
            "hi": [round(float(v), 4) for v in self.hi],
            "height": round(float(self.height), 4),
            "height_observed": bool(self.height_observed),
            "walls": [_round(asdict(w)) for w in self.walls],
            "notches": [_round(asdict(n)) for n in self.notches],
            "openings": [_round(asdict(o)) for o in self.openings],
            "materials": self.materials,
            "info": self.info,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Room:
        if d.get("version") != VERSION:
            raise ValueError(f"room format version {d.get('version')}, expected {VERSION}")
        return cls(
            upright=d["upright"],
            room_type=d["room_type"],
            yaw=float(np.radians(d["yaw_deg"])),
            height=float(d["height"]),
            height_observed=bool(d["height_observed"]),
            walls=[Wall(**w) for w in d["walls"]],
            openings=[Opening(**o) for o in d.get("openings", [])],
            notches=[Notch(**n) for n in d.get("notches", [])],
            materials=d.get("materials", {}),
            info=d.get("info", {}),
        )

    def save(self, scene_dir: str | Path):
        path = Path(scene_dir) / JSON_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, scene_dir: str | Path) -> Room:
        path = Path(scene_dir) / JSON_NAME
        try:
            return cls.from_dict(json.loads(path.read_text()))
        except ValueError as e:
            raise ValueError(f"{path}: {e}") from e


def _round(d: dict) -> dict:
    def r(v):
        if isinstance(v, float):
            return round(v, 4)
        return [r(x) for x in v] if isinstance(v, list) else v

    return {k: r(v) for k, v in d.items()}
