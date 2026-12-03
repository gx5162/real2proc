"""Stage A output: per-scene cameras and depth (``geometry.npz``). numpy only.

Conventions (every stage reads cameras through this module, so they live here):

- ``extrinsics`` are world-to-camera ``[R | t]`` (x_cam = R @ x_world + t), OpenCV
  camera axes: x right, y down, z forward.
- The world frame is the first keyframe's camera (``extrinsics[0] == [I | 0]``).
- ``intrinsics`` are pixel-space K for the saved keyframes, whose size is
  ``image_size``; pixel centers are at integer coordinates.
- ``depth`` is z-depth (along the camera's z-axis), not distance along the ray.
- Units are the model's until ``scale`` is set: multiply depth and translations by
  ``scale`` to get metres (``Geometry.metric``).
- ``gravity`` is the world-frame up vector (unit length), or None if not estimated.

Keyframe images are stored next to the file as ``frames/<frame_id>.png``
(``geometry.frames``), not inside it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

VERSION = 1


@dataclass
class Geometry:
    frame_ids: np.ndarray  # (N,) int, index of each keyframe in the source video
    image_size: tuple[int, int]  # (H, W) of the keyframes and of every per-pixel array
    intrinsics: np.ndarray  # (N, 3, 3) float32
    extrinsics: np.ndarray  # (N, 3, 4) float32, world-to-camera
    depth: np.ndarray  # (N, H, W) float32, z-depth
    depth_conf: np.ndarray  # (N, H, W) float32, higher = more reliable
    scale: float = 1.0  # model units -> metres
    gravity: np.ndarray | None = None  # (3,) world-frame up vector

    def __post_init__(self):
        self.frame_ids = np.asarray(self.frame_ids, dtype=np.int64)
        self.image_size = (int(self.image_size[0]), int(self.image_size[1]))
        self.intrinsics = np.asarray(self.intrinsics, dtype=np.float32)
        self.extrinsics = np.asarray(self.extrinsics, dtype=np.float32)
        self.depth = np.asarray(self.depth, dtype=np.float32)
        self.depth_conf = np.asarray(self.depth_conf, dtype=np.float32)
        self.scale = float(self.scale)
        if self.gravity is not None:
            self.gravity = np.asarray(self.gravity, dtype=np.float32)
        self.validate()

    @property
    def num_frames(self) -> int:
        return len(self.frame_ids)

    def validate(self):
        n, (h, w) = self.num_frames, self.image_size
        expected = {
            "intrinsics": (n, 3, 3),
            "extrinsics": (n, 3, 4),
            "depth": (n, h, w),
            "depth_conf": (n, h, w),
        }
        for name, shape in expected.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name}: shape {getattr(self, name).shape}, expected {shape}")
        if self.frame_ids.shape != (n,):
            raise ValueError(f"frame_ids: shape {self.frame_ids.shape}, expected ({n},)")
        if self.gravity is not None and self.gravity.shape != (3,):
            raise ValueError(f"gravity: shape {self.gravity.shape}, expected (3,)")
        if not self.scale > 0:
            raise ValueError(f"scale must be positive, got {self.scale}")

    def camera_to_world(self) -> np.ndarray:
        """(N, 4, 4) camera-to-world matrices (inverse of the extrinsics)."""
        R, t = self.extrinsics[:, :, :3], self.extrinsics[:, :, 3]
        out = np.tile(np.eye(4, dtype=np.float32), (self.num_frames, 1, 1))
        out[:, :3, :3] = R.transpose(0, 2, 1)
        out[:, :3, 3] = -np.einsum("nji,nj->ni", R, t)
        return out

    def camera_centers(self) -> np.ndarray:
        """(N, 3) camera positions in world coordinates."""
        return self.camera_to_world()[:, :3, 3]

    def metric(self) -> Geometry:
        """Copy with depth and translations multiplied by ``scale`` (and scale = 1)."""
        ext = self.extrinsics.copy()
        ext[:, :, 3] *= self.scale
        return replace(self, extrinsics=ext, depth=self.depth * self.scale, scale=1.0)

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        gravity = self.gravity if self.gravity is not None else np.full(3, np.nan, np.float32)
        np.savez_compressed(
            path,
            version=np.int32(VERSION),
            frame_ids=self.frame_ids,
            image_size=np.array(self.image_size, dtype=np.int32),
            intrinsics=self.intrinsics,
            extrinsics=self.extrinsics,
            depth=self.depth,
            depth_conf=self.depth_conf,
            scale=np.float32(self.scale),
            gravity=gravity.astype(np.float32),
        )

    @classmethod
    def load(cls, path: str | Path) -> Geometry:
        with np.load(path) as f:
            version = int(f["version"])
            if version != VERSION:
                raise ValueError(f"{path}: geometry format version {version}, expected {VERSION}")
            gravity = f["gravity"]
            return cls(
                frame_ids=f["frame_ids"],
                image_size=tuple(f["image_size"]),
                intrinsics=f["intrinsics"],
                extrinsics=f["extrinsics"],
                depth=f["depth"],
                depth_conf=f["depth_conf"],
                scale=float(f["scale"]),
                gravity=None if np.isnan(gravity).any() else gravity,
            )


def frame_path(frames_dir: str | Path, frame_id: int) -> Path:
    """Path of one saved keyframe: ``<frames_dir>/<frame_id:06d>.png``."""
    return Path(frames_dir) / f"{int(frame_id):06d}.png"


def to_first_camera_frame(extrinsics: np.ndarray) -> np.ndarray:
    """Re-express (N, 3, 4) world-to-camera extrinsics so camera 0 is the world frame."""
    n = len(extrinsics)
    E = np.tile(np.eye(4, dtype=np.float64), (n, 1, 1))
    E[:, :3, :] = extrinsics
    out = E @ np.linalg.inv(E[0])
    return out[:, :3, :].astype(np.float32)
