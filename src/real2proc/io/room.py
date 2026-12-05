"""Room stage output: the room's walls, height and type (``<scene>/room.json``). numpy only.

    {
      "version": 1,
      "units": "metres; +z up; floor at z = 0",
      "upright": [[...4x4...]],       # geometry.npz world (model units) -> this frame
      "room_type": "living-room",     # Infinigen room type: picks materials and fixtures
      "yaw_deg": 44.6,                # the room's x axis, turned from the scene's x
      "lo": [-0.5, -4.9], "hi": [4.9, 1.7],   # inside of the walls, room frame (x, y)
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
         "bottom": 0.0, "top": 2.05, "num_views": 12, "wall_dist": 0.03}
      ],
      "materials": {                  # picked from the video (room/materials.py)
        "wall": {"material": "infinigen.assets.materials.ceramic.plaster.Plaster",
                 "seed": 5, "score": 0.71, ...},
        "floor": {...}
      },
      "info": {...}                   # how each value was found (room/layout.py)
    }

The room is a box: in the room frame (the scene frame turned by ``yaw`` about z), its
inside spans ``lo``..``hi`` in x and y and 0..``height`` in z. ``observed`` walls were
fitted to the scan; the others close the room around everything that was seen.

A wall's ``plane`` is the plane fitted to the scan, ``[nx, ny, nz, d]`` with the unit
normal pointing into the room (``n . p = d`` on it), in the scene frame; scans warp,
so it may lean and turn a little from the box's wall. An opening spans ``start``..``end``
along its wall (the room-frame y of an x wall, the x of a y wall) and ``bottom``..``top``
in z; ``object_id`` is its stage B object.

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
class Room:
    upright: np.ndarray  # (4, 4) geometry world (model units) -> scene frame (metres)
    room_type: str
    yaw: float  # radians
    height: float
    height_observed: bool
    walls: list[Wall]
    openings: list[Opening] = field(default_factory=list)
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
        """(4, 2) floor corners in the scene frame, counter-clockwise."""
        (x0, y0), (x1, y1) = self.lo, self.hi
        xy = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        return xy @ self.pose()[:2, :2].T

    def contains(self, points: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """(P,) bool: scene-frame points (P, 2 or 3) inside the walls, ``margin`` in."""
        xy = np.asarray(points, dtype=np.float64)[:, :2] @ self.pose()[:2, :2]
        return ((xy >= self.lo + margin) & (xy <= self.hi - margin)).all(axis=1)

    def floor_plan(self, wall_thickness: float) -> dict:
        """Infinigen floor plan (``PredefinedFloorPlanSolver``) in the room frame.

        Infinigen centres each wall on the plan's outline and raises the floor by half
        a wall, so the outline is this room grown by half a wall on every side; built,
        it must be moved down by ``wall_thickness / 2`` and given a wall height of
        ``height + wall_thickness`` (``assembly.room``)."""
        import shapely

        half = wall_thickness / 2
        (x0, y0), (x1, y1) = self.lo - half, self.hi + half
        return {"rooms": {f"{self.room_type}_0/0": {"shape": shapely.box(x0, y0, x1, y1)}}}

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
