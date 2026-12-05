"""Stage E output: the scene program (``<scene>/scene.json``). numpy only.

Everything needed to rebuild the scene from Infinigen generators, plus where each
object came from:

    {
      "version": 1,
      "units": "metres; +z up; floor at z = 0",
      "upright": [[...4x4...]],         # geometry.npz world (model units) -> this frame
      "floor_known": true,
      "objects": [
        {"id": 0, "generator": "cabinet", "seed": 0, "params": {...},
         "pose": [[...4x4...]],         # rigid: rotation about z + translation
         "stretch": [1.1, 0.9, 1.0],    # along the asset's own axes, before the pose
         "sim": "sim/0/cabinet.urdf",   # the asset with the stretch built in
         "source": {"label_confidence": 0.93, "spread": 4.2, "fit_inliers": 0.71,
                    "fit_score": 0.016, "ambiguous": false}}
      ],
      "skipped": {"3": "stage C: model was not trained on 'trash'"},
      "room": {"seed": 0, "wall_thickness": 0.2, "skirting": true, "sim": "sim/room.urdf",
               "room_type": "living-room", "yaw_deg": ..., "lo": ..., "hi": ...,
               "height": 2.6, "walls": [...], ...}   # room.json + how it was built
    }

An asset point q (the generator's own frame, as ``build_asset`` makes it) goes to
``pose @ [stretch * q, 1]``; a point of the ``sim`` model (already stretched) goes to
``pose @ [q, 1]``. ``matrix()`` is both in one affine.

``room`` (absent without run_room.py) is the room stage's layout (``io.room``) and
what assembly built from it: Infinigen's walls, floor and ceiling from ``seed``, and
``sim``, the room as static slabs ``wall_thickness`` thick.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from real2proc.io.room import Room

VERSION = 1
JSON_NAME = "scene.json"
UNITS = "metres; +z up; floor at z = 0"


@dataclass
class SceneObject:
    id: int
    generator: str
    seed: int
    params: dict
    pose: np.ndarray  # (4, 4) rigid
    stretch: np.ndarray  # (3,)
    sim: str | None = None  # model file relative to the scene directory
    source: dict = field(default_factory=dict)

    def __post_init__(self):
        self.pose = np.asarray(self.pose, dtype=np.float64)
        self.stretch = np.asarray(self.stretch, dtype=np.float64)
        R = self.pose[:3, :3]
        if self.pose.shape != (4, 4) or not np.allclose(R @ R.T, np.eye(3), atol=1e-4):
            raise ValueError(f"object {self.id}: pose must be a rigid (4, 4) transform")
        if self.stretch.shape != (3,) or not (self.stretch > 0).all():
            raise ValueError(f"object {self.id}: stretch must be 3 positive numbers")

    def matrix(self) -> np.ndarray:
        """(4, 4) affine: generator frame -> scene frame (stretch, then pose)."""
        return self.pose @ np.diag([*self.stretch, 1.0])

    @classmethod
    def from_matrix(cls, matrix: np.ndarray, **kw) -> SceneObject:
        """Split an affine ``R @ diag(s) | t`` (R a rotation) into pose and stretch."""
        A = np.asarray(matrix, dtype=np.float64)
        s = np.linalg.norm(A[:3, :3], axis=0)
        pose = np.eye(4)
        pose[:3, :3] = A[:3, :3] / s
        pose[:3, 3] = A[:3, 3]
        return cls(pose=pose, stretch=s, **kw)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "generator": self.generator,
            "seed": self.seed,
            "params": self.params,
            "pose": [[round(float(v), 6) for v in row] for row in self.pose],
            "stretch": [round(float(v), 6) for v in self.stretch],
            "sim": self.sim,
            "source": self.source,
        }


@dataclass
class SceneRoom:
    layout: Room
    seed: int = 0  # Infinigen's room materials
    wall_thickness: float = 0.2
    skirting: bool = True  # skirting boards along the floor and ceiling
    sim: str | None = None  # URDF relative to the scene directory

    def to_dict(self) -> dict:
        build = {"seed": self.seed, "wall_thickness": self.wall_thickness,
                 "skirting": self.skirting, "sim": self.sim}  # fmt: skip
        return {**build, **self.layout.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> SceneRoom:
        d = dict(d)
        build = {k: d.pop(k) for k in ("seed", "wall_thickness", "skirting", "sim") if k in d}
        return cls(Room.from_dict(d), **build)


@dataclass
class Scene:
    upright: np.ndarray  # (4, 4) geometry world (model units) -> scene frame (metres)
    floor_known: bool
    objects: list[SceneObject]
    skipped: dict[int, str] = field(default_factory=dict)
    room: SceneRoom | None = None

    def __post_init__(self):
        self.upright = np.asarray(self.upright, dtype=np.float64)

    def get(self, object_id: int) -> SceneObject | None:
        return next((o for o in self.objects if o.id == object_id), None)

    def save(self, scene_dir: str | Path):
        d = {
            "version": VERSION,
            "units": UNITS,
            "upright": [[round(float(v), 8) for v in row] for row in self.upright],
            "floor_known": bool(self.floor_known),
            "objects": [o.to_dict() for o in self.objects],
            "skipped": {str(k): v for k, v in sorted(self.skipped.items())},
        }
        if self.room is not None:
            d["room"] = self.room.to_dict()
        path = Path(scene_dir) / JSON_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, indent=2) + "\n")

    @classmethod
    def load(cls, scene_dir: str | Path) -> Scene:
        path = Path(scene_dir) / JSON_NAME
        d = json.loads(path.read_text())
        if d.get("version") != VERSION:
            raise ValueError(f"{path}: scene format version {d.get('version')}, expected {VERSION}")
        return cls(
            upright=d["upright"],
            floor_known=d["floor_known"],
            objects=[SceneObject(**o) for o in d["objects"]],
            skipped={int(k): v for k, v in d["skipped"].items()},
            room=SceneRoom.from_dict(d["room"]) if d.get("room") else None,
        )
