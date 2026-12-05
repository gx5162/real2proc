"""Stage C output: generator params per object (``<scene>/params.json``).

    {
      "version": 1,
      "checkpoint": "logs/c1_small/last.pt",
      "objects": [
        {"id": 0, "generator": "cabinet", "seed": 0, "params": {...},
         "view": "crops/0/000148.png", "spread": 0.41, "num_samples": 48, "x": [...]}
      ],
      "skipped": {"3": "model was not trained on 'trash'"}
    }

Object ids are stage B's (instances.json). ``generator`` / ``seed`` / ``params`` are what
``procgen.export.export_asset`` takes, so one object can be rebuilt with
``scripts/export_asset.py -n <generator> --params <file with that record>``. ``view`` is
the crop the chosen sample came from; ``spread`` is the samples' mean distance to it in
encoded space (higher = the model is less sure); ``x`` is the chosen encoded vector.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

VERSION = 1
JSON_NAME = "params.json"


@dataclass
class ObjectParams:
    id: int
    generator: str
    params: dict
    seed: int = 0
    view: str | None = None
    spread: float | None = None
    num_samples: int = 0
    x: list[float] = field(default_factory=list)


@dataclass
class Programs:
    checkpoint: str
    objects: list[ObjectParams]
    skipped: dict[int, str] = field(default_factory=dict)  # object id -> reason

    def save(self, scene_dir: str | Path):
        d = {
            "version": VERSION,
            "checkpoint": self.checkpoint,
            "objects": [asdict(o) for o in self.objects],
            "skipped": {str(k): v for k, v in sorted(self.skipped.items())},
        }
        path = Path(scene_dir) / JSON_NAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, indent=2) + "\n")

    @classmethod
    def load(cls, scene_dir: str | Path) -> Programs:
        path = Path(scene_dir) / JSON_NAME
        d = json.loads(path.read_text())
        if d.get("version") != VERSION:
            raise ValueError(
                f"{path}: params format version {d.get('version')}, expected {VERSION}"
            )
        return cls(
            checkpoint=d["checkpoint"],
            objects=[ObjectParams(**o) for o in d["objects"]],
            skipped={int(k): v for k, v in d["skipped"].items()},
        )

    def get(self, object_id: int) -> ObjectParams | None:
        return next((o for o in self.objects if o.id == object_id), None)
