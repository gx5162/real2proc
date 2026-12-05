"""Doors and windows in the room's walls (numpy only).

For each stage B object found as a door or window, in the upright frame (metres, +z
up, floor at z = 0):

1. **Its wall.** Its points' median distance in front of each seen wall's fitted
   plane; the wall it is nearest to (or furthest behind) wins, if the object is within
   ``on_wall_tol`` in front of it. A cabinet door stands in front of the wall by the
   cabinet's depth and is not a room door. Points behind a wall count too: through
   an open door or a window the scan sees the next room or the outside.
2. **Its extent.** Depth through glass and open doorways is unreliable, so the
   opening is measured on the wall plane itself: the object's mask pixels in every
   keyframe are cast as rays from the camera onto the plane, and the hits'
   percentiles along the wall and in z give start, end, bottom and top.
3. **Checks.** A door reaches the floor, is tall enough and door-wide; a window is
   at least ``window_min_size`` each way. Rejected objects are listed with the reason.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from real2proc.io.geometry import Geometry
from real2proc.io.room import Opening, Room

KINDS = ("door", "window")


@dataclass
class Config:
    # an object is on a wall when its points' median is at most this far in front of it
    on_wall_tol: float = 0.15
    min_points: int = 50
    # cast every pixel_stride-th mask pixel (each way) as a ray
    pixel_stride: int = 2
    min_hits: int = 50
    # extent of the hits on the wall: these percentiles along it and in z
    low_percentile: float = 2.0
    high_percentile: float = 98.0
    # a door's bottom is within door_floor_tol of the floor, it is at least
    # door_min_height tall and door_width wide (min, max)
    door_floor_tol: float = 0.25
    door_min_height: float = 1.5
    door_width: tuple[float, float] = (0.5, 1.6)
    # a window is at least this wide and tall
    window_min_size: float = 0.3

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown opening settings: {sorted(unknown)}")
        d = dict(d)
        if "door_width" in d:
            d["door_width"] = tuple(d["door_width"])
        return cls(**d)


def mask_rays(geom: Geometry, masks: np.ndarray, upright: np.ndarray, stride: int):
    """Rays through an object's mask pixels, in the upright frame: (origins (R, 3),
    directions (R, 3), keyframe index (R,)). ``masks`` is (N, H, W) bool, one per
    keyframe; pixel (u, v) is the ray through K^-1 [u, v, 1] (``unproject_depth``)."""
    A = upright[:3, :3]
    centres = geom.camera_centers().astype(np.float64) @ A.T + upright[:3, 3]
    origins, dirs, views = [], [], []
    for i in np.flatnonzero(masks.reshape(len(masks), -1).any(axis=1)):
        v, u = np.nonzero(masks[i][::stride, ::stride])
        pix = np.stack([u * stride, v * stride, np.ones_like(u)], axis=1).astype(np.float64)
        cam = pix @ np.linalg.inv(geom.intrinsics[i].astype(np.float64)).T
        world = cam @ geom.extrinsics[i, :, :3].astype(np.float64)  # R^T d
        dirs.append(world @ A.T)
        origins.append(np.repeat(centres[i][None], len(u), axis=0))
        views.append(np.full(len(u), i))
    if not dirs:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, int)
    return np.concatenate(origins), np.concatenate(dirs), np.concatenate(views)


def _signed(points: np.ndarray, plane: list[float]) -> np.ndarray:
    """Distance in front of the plane (into the room); negative behind it."""
    return points @ np.asarray(plane[:3]) - plane[3]


def locate(
    room: Room,
    object_id: int,
    kind: str,
    points: np.ndarray,
    rays: tuple[np.ndarray, np.ndarray, np.ndarray],
    cfg: Config,
) -> tuple[Opening | None, str]:
    """(the opening, "") or (None, why not) for one door or window object, from its
    upright points and its mask rays (``mask_rays``)."""
    if kind not in KINDS:
        raise ValueError(f"kind {kind!r} not in {KINDS}")
    walls = [w for w in room.walls if w.observed and w.plane is not None]
    if len(points) < cfg.min_points:
        return None, f"too few points ({len(points)})"
    if not walls:
        return None, "no wall seen"
    dist = {w.side: float(np.median(_signed(points, w.plane))) for w in walls}
    side = min(dist, key=dist.get)
    if dist[side] > cfg.on_wall_tol:
        return None, f"not on a wall ({dist[side]:.2f} m in front of wall {side})"

    plane = room.wall(side).plane
    n, off = np.asarray(plane[:3]), plane[3]
    origins, dirs, views = rays
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (off - origins @ n) / (dirs @ n)
    ok = np.isfinite(t) & (t > 0)
    if ok.sum() < cfg.min_hits:
        return None, f"too few mask rays reach wall {side} ({int(ok.sum())})"
    hits = origins[ok] + t[ok, None] * dirs[ok]
    axis = room.along(side)
    along = (hits[:, :2] @ room.pose()[:2, :2])[:, axis]
    lo, hi = cfg.low_percentile, cfg.high_percentile
    start, end = np.percentile(along, [lo, hi])
    bottom, top = np.percentile(hits[:, 2], [lo, hi])
    start, end = max(start, room.lo[axis]), min(end, room.hi[axis])
    bottom, top = max(bottom, 0.0), min(top, room.height)
    width, height = end - start, top - bottom

    if kind == "door":
        if bottom > cfg.door_floor_tol:
            return None, f"door does not reach the floor (bottom at {bottom:.2f} m)"
        if height < cfg.door_min_height:
            return None, f"door too short ({height:.2f} m)"
        if not cfg.door_width[0] <= width <= cfg.door_width[1]:
            return None, f"not door-wide ({width:.2f} m)"
        bottom = 0.0
    elif min(width, height) < cfg.window_min_size:
        return None, f"window too small ({width:.2f} x {height:.2f} m)"
    opening = Opening(object_id, kind, side, float(start), float(end), float(bottom),
                      float(top), len(np.unique(views[ok])), round(dist[side], 3))  # fmt: skip
    return opening, ""
