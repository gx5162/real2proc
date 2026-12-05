"""Stage D output: where every asset goes (``<scene>/placements.json``). numpy only.

    {
      "version": 1,
      "upright": [[...4x4...]],      # world (geometry.npz, model units) -> upright frame
      "floor_known": true,
      "objects": [
        {"id": 0, "generator": "cabinet", "asset": "assets/0/cabinet.urdf",
         "matrix": [[...4x4...]],    # asset frame -> upright frame (rotation x scale)
         "yaw_deg": 92.1, "scale": [1.1, 0.9, 1.0], "translation": [...],
         "on_floor": true, "score": 0.011, "inliers": 0.83, "rms": 0.007,
         "start": 1, "scores": [...], "ambiguous": false,
         "box": {"center": [...], "yaw_deg": 2.1, "size": [...], "on_floor": true,
                 "num_points": 2311}}
      ],
      "skipped": {"3": "no asset (run run_inverse.py --export)"}
    }

The upright frame is metres, +z up, floor at z = 0 (``geometry.scale.upright_transform``).
An asset point q (its URDF frame, every joint at 0) goes to ``matrix @ [q, 1]`` there,
and to ``inv(upright) @ matrix @ [q, 1]`` in geometry.npz's world frame. ``matrix`` is
``R_z(yaw) @ diag(scale)`` plus a translation: ``scale`` is how much the predicted asset
had to be stretched along its own axes to fit the points (1 = stage C's size was
right). ``box`` is the first guess from the points alone (``placement.obb``); ``score``,
``inliers`` and ``rms`` are in metres / fractions (``placement.icp``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

VERSION = 1
JSON_NAME = "placements.json"


@dataclass
class Placement:
    id: int
    generator: str
    asset: str  # URDF path relative to the scene directory
    matrix: np.ndarray  # (4, 4) asset frame -> upright frame
    info: dict = field(default_factory=dict)  # fit details (yaw_deg, scale, score, box...)

    def __post_init__(self):
        self.matrix = np.asarray(self.matrix, dtype=np.float64)
        if self.matrix.shape != (4, 4):
            raise ValueError(f"object {self.id}: matrix shape {self.matrix.shape}")

    def to_dict(self) -> dict:
        d = {"id": self.id, "generator": self.generator, "asset": self.asset}
        d["matrix"] = [[round(float(v), 6) for v in row] for row in self.matrix]
        d.update({k: v for k, v in self.info.items() if k != "matrix"})
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Placement:
        d = dict(d)
        base = {k: d.pop(k) for k in ("id", "generator", "asset", "matrix")}
        return cls(**base, info=d)


@dataclass
class Placements:
    upright: np.ndarray  # (4, 4) world (model units) -> upright frame (metres)
    floor_known: bool
    objects: list[Placement]
    skipped: dict[int, str] = field(default_factory=dict)  # object id -> reason

    def __post_init__(self):
        self.upright = np.asarray(self.upright, dtype=np.float64)

    def to_world(self, object_id: int) -> np.ndarray:
        """(4, 4) asset frame -> geometry.npz world frame (model units)."""
        return np.linalg.inv(self.upright) @ self.get(object_id).matrix

    def get(self, object_id: int) -> Placement | None:
        return next((o for o in self.objects if o.id == object_id), None)

    def save(self, scene_dir: str | Path):
        d = {
            "version": VERSION,
            "upright": [[round(float(v), 8) for v in row] for row in self.upright],
            "floor_known": bool(self.floor_known),
            "objects": [o.to_dict() for o in self.objects],
            "skipped": {str(k): v for k, v in sorted(self.skipped.items())},
        }
        path = Path(scene_dir) / JSON_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, indent=2) + "\n")

    @classmethod
    def load(cls, scene_dir: str | Path) -> Placements:
        path = Path(scene_dir) / JSON_NAME
        d = json.loads(path.read_text())
        if d.get("version") != VERSION:
            raise ValueError(
                f"{path}: placements format version {d.get('version')}, expected {VERSION}"
            )
        return cls(
            upright=d["upright"],
            floor_known=d["floor_known"],
            objects=[Placement.from_dict(o) for o in d["objects"]],
            skipped={int(k): v for k, v in d["skipped"].items()},
        )
