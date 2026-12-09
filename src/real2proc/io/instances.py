"""Stage B output: object instances found by SAM 3 (numpy only).

A scene directory holds

    instances.json      one record per object (below)
    masks.npz           (num_objects, num_keyframes, H, W) bool masks, bit-packed
    crops/<id>/<frame_id>.png   RGBA crops from the source video (alpha = mask)
    points/<id>.ply     object point cloud (world frame of geometry.npz)

Masks are at the keyframe size of ``geometry.npz`` (``image_size``), aligned
pixel for pixel with its depth, and indexed like its ``frame_ids``. Boxes are
``[x0, y0, x1, y1]`` in those keyframe pixels. Crops come from the full-resolution
video frames. Points, centroids and extents are in the geometry's model units
(like its depth): multiply by ``Geometry.scale`` for metres.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

VERSION = 1
JSON_NAME = "instances.json"
MASKS_NAME = "masks.npz"


@dataclass
class KeyframeView:
    frame_id: int
    score: float  # SAM 3 detection score in this frame
    box: list[float]  # [x0, y0, x1, y1] in keyframe pixels
    area: float  # mask area as a fraction of the image


@dataclass
class ObjectInstance:
    id: int
    generator: str  # winning category
    confidence: float  # winning share of the vote, in (0, 1]
    votes: dict[str, float]  # generator (or "ignore") -> vote weight
    prompts: list[str]  # text prompts that found this object
    num_frames: int  # video frames SAM 3 tracked it in
    max_score: float
    keyframes: list[KeyframeView] = field(default_factory=list)  # keyframes it is visible in
    crops: list[str] = field(default_factory=list)  # paths relative to the scene directory
    points: str | None = None  # .ply path relative to the scene directory
    num_points: int = 0
    centroid: list[float] | None = None  # median of the object points, world frame
    extent: list[float] | None = None  # 5-95 percentile size along world x, y, z

    @classmethod
    def from_dict(cls, d: dict) -> ObjectInstance:
        d = dict(d)
        d["keyframes"] = [KeyframeView(**k) for k in d.get("keyframes", [])]
        return cls(**d)


@dataclass
class Instances:
    frame_ids: np.ndarray  # (N,) keyframe ids, same as geometry.npz
    image_size: tuple[int, int]  # (H, W) keyframe size, same as geometry.npz
    source_size: tuple[int, int]  # (H, W) of the video frames the crops come from
    objects: list[ObjectInstance]
    masks: np.ndarray  # (num_objects, N, H, W) bool
    # objects found but left out: generator and why (instances.lift)
    dropped: list[dict] = field(default_factory=list)
    # every SAM 3 detection ("track"): prompt, score, keyframes, the object it went
    # into (or why none) per keyframe (instances.maskgraph)
    tracks: list[dict] = field(default_factory=list)

    def __post_init__(self):
        self.frame_ids = np.asarray(self.frame_ids, dtype=np.int64)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        self.source_size = (int(self.source_size[0]), int(self.source_size[1]))
        self.masks = np.asarray(self.masks, dtype=bool)
        if self.masks.size == 0:
            self.masks = self.masks.reshape(
                len(self.objects), len(self.frame_ids), *self.image_size
            )
        self.validate()

    def validate(self):
        expected = (len(self.objects), len(self.frame_ids), *self.image_size)
        if self.masks.shape != expected:
            raise ValueError(f"masks: shape {self.masks.shape}, expected {expected}")
        ids = [o.id for o in self.objects]
        if ids != list(range(len(ids))):
            raise ValueError(f"object ids must be 0..{len(ids) - 1} in order, got {ids}")
        known = set(self.frame_ids.tolist())
        for o in self.objects:
            bad = [k.frame_id for k in o.keyframes if k.frame_id not in known]
            if bad:
                raise ValueError(f"object {o.id}: keyframes {bad} not in frame_ids")

    def mask(self, object_id: int, frame_id: int) -> np.ndarray:
        """(H, W) bool mask of one object in one keyframe."""
        (i,) = np.flatnonzero(self.frame_ids == frame_id)
        return self.masks[object_id, i]

    def save(self, scene_dir: str | Path):
        scene_dir = Path(scene_dir)
        scene_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "version": VERSION,
            "frame_ids": self.frame_ids.tolist(),
            "image_size": list(self.image_size),
            "source_size": list(self.source_size),
            "objects": [asdict(o) for o in self.objects],
            "dropped": self.dropped,
            "tracks": self.tracks,
        }
        (scene_dir / JSON_NAME).write_text(json.dumps(meta, indent=2))
        np.savez_compressed(
            scene_dir / MASKS_NAME,
            packed=np.packbits(self.masks, axis=-1),
            shape=np.array(self.masks.shape, dtype=np.int64),
        )

    @classmethod
    def load(cls, scene_dir: str | Path) -> Instances:
        scene_dir = Path(scene_dir)
        meta = json.loads((scene_dir / JSON_NAME).read_text())
        if meta.get("version") != VERSION:
            raise ValueError(
                f"{scene_dir / JSON_NAME}: format version {meta.get('version')}, expected {VERSION}"
            )
        with np.load(scene_dir / MASKS_NAME) as f:
            shape = tuple(int(s) for s in f["shape"])
            masks = np.unpackbits(f["packed"], axis=-1, count=shape[-1]).astype(bool)
        return cls(
            frame_ids=meta["frame_ids"],
            image_size=tuple(meta["image_size"]),
            source_size=tuple(meta["source_size"]),
            objects=[ObjectInstance.from_dict(o) for o in meta["objects"]],
            masks=masks.reshape(shape),
            dropped=meta.get("dropped", []),
            tracks=meta.get("tracks", []),
        )
