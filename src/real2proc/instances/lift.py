"""3D instances from SAM 3's per-keyframe detections (numpy only).

SAM 3 runs on every keyframe on its own (``sam3.Sam3Detector``): no tracking, so no
track ids to repair. Which detections are one object, and which points belong to it,
is decided in 3D:

1. **Masks -> objects.** The mask graph (``instances.maskgraph.cluster``) with every
   detection its own node: two masks are one object if the other views that see both
   put them in one mask.
2. **Scene voxels.** The confident depth of every keyframe, fused into voxels of
   ``voxel`` x the scene's median depth (~2 cm in a room).
3. **Ownership.** Every keyframe that sees a voxel (it projects into the image, with
   depth agreeing to ``depth_tol``: not hidden, not out of view) votes for the object
   whose mask covers it there (the smallest, when masks are nested: a box on a
   dresser), or for none. A voxel belongs to the object with at least ``majority`` of
   its views and at least ``min_votes`` of them; otherwise to no object (wall, floor,
   or views disagree). An object is the points of its voxels; one left with fewer than
   ``min_voxels`` (every view puts its points in other objects) is dropped.
4. **Views.** Per keyframe, the share of the object's voxels visible there. Crops come
   from keyframes with a mask of the object, the most visible and largest first, each
   ``crop_min_angle`` from the others; a keyframe whose mask covers less than
   ``mask_agree`` of the visible voxels is skipped (a partial or wrong mask).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from real2proc.geometry.unproject import unproject_depth
from real2proc.io.geometry import Geometry


@dataclass
class LiftConfig:
    # voxel edge, x the scene's median depth (~2 cm in a room)
    voxel: float = 0.01
    # a keyframe sees a voxel when its depth there agrees to this (relative)
    depth_tol: float = 0.05
    # a voxel belongs to an object when at least `majority` of the keyframes that see
    # it, and at least min_votes of them, have it inside that object's mask
    majority: float = 0.5
    min_votes: int = 2
    # objects keep at least this many voxels, or are dropped
    min_voxels: int = 20
    # a crop's mask covers at least this share of the object's voxels visible there
    mask_agree: float = 0.5

    @classmethod
    def from_dict(cls, d: dict) -> LiftConfig:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown lift settings: {sorted(unknown)}")
        return cls(**d)


def _project(centers, geom: Geometry, k: int, tol: float):
    """(visible (V,) bool, u, v int pixel coordinates) of voxel centers in keyframe k."""
    h, w = geom.image_size
    E = geom.extrinsics[k].astype(np.float64)
    cam = centers @ E[:, :3].T + E[:, 3]
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uvw = cam @ geom.intrinsics[k].astype(np.float64).T
        u = np.rint(uvw[:, 0] / z)
        v = np.rint(uvw[:, 1] / z)
    inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    ui = np.where(inside, u, 0).astype(np.int64)
    vi = np.where(inside, v, 0).astype(np.int64)
    d = geom.depth[k][vi, ui]
    visible = inside & np.isfinite(d) & (d > 0) & (np.abs(z - d) <= tol * d)
    return visible, ui, vi


def own(
    candidates: list[dict],
    geom: Geometry,
    images: np.ndarray,
    conf: np.ndarray,
    cfg: LiftConfig,
    num_crops: int,
    crop_min_angle: float,
) -> tuple[list[dict], list[dict], dict]:
    """Give each candidate (from ``maskgraph.cluster``) its voxels: adds ``points``
    ((P, 3) world, (P, 3) uint8 colors) and ``crop_frames`` (keyframe indices).
    -> (kept candidates, dropped [{generator, why}], stats)."""
    valid = np.isfinite(geom.depth) & (geom.depth > 0)
    median_depth = float(np.median(geom.depth[valid]))
    world = unproject_depth(geom.depth, geom.intrinsics, geom.extrinsics)
    pts = world[conf].astype(np.float64)
    cols = images[conf]
    del world

    # voxels
    size = cfg.voxel * median_depth
    cell = np.floor(pts / size).astype(np.int64)
    cell -= cell.min(axis=0)
    dims = cell.max(axis=0) + 1
    _, vox = np.unique(np.ravel_multi_index(cell.T, dims), return_inverse=True)
    n_vox = int(vox.max()) + 1
    count = np.bincount(vox, minlength=n_vox)
    centers = np.stack([np.bincount(vox, pts[:, i], n_vox) for i in range(3)], 1)
    centers /= count[:, None]

    # label maps: per keyframe, the object whose mask covers each pixel (smallest wins)
    n_obj = len(candidates)
    h, w = geom.image_size
    labels = np.full((geom.num_frames, h, w), -1, np.int32)
    for k in range(geom.num_frames):
        here = [(int(c["masks"][k].sum()), g) for g, c in enumerate(candidates) if k in c["masks"]]
        for _, g in sorted(here, reverse=True):
            labels[k][candidates[g]["masks"][k]] = g

    # ownership votes
    votes = np.zeros((n_vox, max(n_obj, 1)), np.int16)
    seen = np.zeros(n_vox, np.int32)
    for k in range(geom.num_frames):
        vis, u, v = _project(centers, geom, k, cfg.depth_tol)
        seen += vis
        lab = labels[k][v, u]
        hit = vis & (lab >= 0)
        votes[np.flatnonzero(hit), lab[hit]] += 1
    best = votes.argmax(axis=1)
    top = votes.max(axis=1)
    owner = np.where((top >= cfg.min_votes) & (top >= cfg.majority * seen) & (n_obj > 0), best, -1)
    n_owned = np.bincount(owner[owner >= 0], minlength=n_obj)

    # per object and keyframe: voxels visible there, and how many its mask covers
    n_vis = np.zeros((n_obj, geom.num_frames), np.int64)
    n_cov = np.zeros((n_obj, geom.num_frames), np.int64)
    owned = owner >= 0
    for k in range(geom.num_frames):
        vis, u, v = _project(centers, geom, k, cfg.depth_tol)
        sel = vis & owned
        n_vis[:, k] = np.bincount(owner[sel], minlength=n_obj)
        lab = labels[k][v[sel], u[sel]]
        n_cov[:, k] = np.bincount(owner[sel][lab == owner[sel]], minlength=n_obj)

    centers_cam = geom.camera_centers()
    point_owner = owner[vox]
    kept, dropped = [], []
    for g, c in enumerate(candidates):
        if n_owned[g] < cfg.min_voxels:
            dropped.append({"generator": c["generator"],
                            "why": f"its points belong to other objects ({n_owned[g]} voxels)"})  # fmt: skip
            continue
        mine = point_owner == g
        c["points"] = (pts[mine].astype(np.float32), cols[mine])
        c["voxels"] = int(n_owned[g])
        frac = n_vis[g] / n_owned[g]
        agree = np.divide(n_cov[g], n_vis[g], out=np.zeros(geom.num_frames), where=n_vis[g] > 0)
        c["visible"] = {k: round(float(frac[k]), 3) for k in c["masks"]}
        quality = {k: float(frac[k]) * float(c["masks"][k].mean())
                   for k in c["masks"] if agree[k] >= cfg.mask_agree}  # fmt: skip
        centroid = np.median(c["points"][0], axis=0)
        c["crop_frames"] = _spread(quality, centers_cam, centroid, num_crops, crop_min_angle)
        kept.append(c)
    stats = {"voxels": n_vox, "voxels_owned": int(owned.sum()), "voxel_size": size,
             "dropped_no_points": len(dropped)}  # fmt: skip
    return kept, dropped, stats


def _spread(quality: dict, cams: np.ndarray, centroid, num: int, min_angle: float) -> list[int]:
    """Keyframes by quality, each at least min_angle (viewing direction) from those chosen."""
    cos_min = np.cos(np.radians(min_angle))
    chosen, dirs = [], {}
    for k in sorted(quality, key=lambda k: -quality[k]):
        if len(chosen) == num:
            break
        d = centroid - cams[k]
        dirs[k] = d / (np.linalg.norm(d) or 1.0)
        if all(float(dirs[k] @ dirs[j]) < cos_min for j in chosen):
            chosen.append(k)
    return chosen
