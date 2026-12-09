"""SAM 3 detections + geometry -> object instances (numpy / OpenCV, no model).

SAM 3 detects the prompts in each keyframe on its own (``sam3.Sam3Detector``); each
detection is a "track" of one mask in ``Tracks``. Objects are decided in 3D:

1. Which masks are one object: the mask graph (``instances.maskgraph``), a
   multi-view consensus test over every keyframe mask. The category is voted over the
   object's masks (score x mask area, per generator); an object whose vote goes to
   "ignore" (a look-alike prompt) is dropped.
2. Which points are the object's: every scene voxel goes to the object whose masks
   cover it in most views that see it (``instances.lift``).
3. Crops: the keyframes where most of the object is visible and its mask agrees with
   its points, at least ``crop_min_angle`` apart in viewing direction, cut from the
   full-resolution video frames as RGBA (alpha = SAM 3's mask).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from real2proc.geometry.unproject import confidence_mask, save_ply
from real2proc.instances.vocabulary import Vocabulary
from real2proc.io.geometry import Geometry
from real2proc.io.instances import Instances, KeyframeView, ObjectInstance


@dataclass
class Detection:
    track: int  # detection id (one mask; a SAM 3 object id when tracking)
    frame_id: int
    score: float
    area: float  # mask area / image area
    box: list[float]  # [x0, y0, x1, y1], source-frame pixels


@dataclass
class Tracks:
    """What SAM 3 found in the keyframes, independent of the model: each detection is
    its own track, with one mask."""

    frame_ids: list[int]  # video frames that were processed (the keyframes)
    source_size: tuple[int, int]  # (H, W) of the video frames
    prompt: dict[int, str] = field(default_factory=dict)  # track -> prompt that found it
    detections: list[Detection] = field(default_factory=list)
    masks: dict[int, dict[int, np.ndarray]] = field(default_factory=dict)  # frame -> track -> mask

    def save(self, path: str | Path):
        """Write to one .npz (masks bit-packed), so aggregation can be rerun without SAM 3."""
        import json

        keys = [(f, t) for f, by_track in sorted(self.masks.items()) for t in sorted(by_track)]
        d = self.detections
        np.savez_compressed(
            path,
            frame_ids=np.asarray(self.frame_ids, np.int64),
            source_size=np.asarray(self.source_size, np.int64),
            prompt=json.dumps({str(k): v for k, v in self.prompt.items()}),
            det_track=np.array([x.track for x in d], np.int64),
            det_frame=np.array([x.frame_id for x in d], np.int64),
            det_score=np.array([x.score for x in d], np.float64),
            det_area=np.array([x.area for x in d], np.float64),
            det_box=np.array([x.box for x in d], np.float64).reshape(-1, 4),
            mask_keys=np.array(keys, np.int64).reshape(-1, 2),
            masks=np.stack([np.packbits(self.masks[f][t], axis=-1) for f, t in keys])
            if keys
            else np.zeros((0, 1, 1), np.uint8),
        )

    @classmethod
    def load(cls, path: str | Path) -> Tracks:
        import json

        with np.load(path) as z:
            h, w = (int(v) for v in z["source_size"])
            t = cls(frame_ids=z["frame_ids"].tolist(), source_size=(h, w))
            t.prompt = {int(k): v for k, v in json.loads(str(z["prompt"])).items()}
            for tr, f, sc, ar, box in zip(z["det_track"], z["det_frame"], z["det_score"],
                                          z["det_area"], z["det_box"]):  # fmt: skip
                t.detections.append(Detection(int(tr), int(f), float(sc), float(ar), box.tolist()))
            for (f, tr), packed in zip(z["mask_keys"], z["masks"]):
                m = np.unpackbits(packed, axis=-1, count=w).astype(bool)
                t.masks.setdefault(int(f), {})[int(tr)] = m
        return t


@dataclass
class Config:
    # mask graph settings (instances.maskgraph.GraphConfig) and voxel ownership settings
    # (instances.lift.LiftConfig); defaults for those left out
    graph: dict = field(default_factory=dict)
    lift: dict = field(default_factory=dict)
    # crops: up to num_crops keyframes per object, crop_min_angle degrees apart
    num_crops: int = 6
    crop_min_angle: float = 15.0
    crop_size: int = 256
    crop_margin: float = 0.1
    # scene points: this fraction of the scene's pixels, by depth confidence
    conf_keep: float = 0.7
    # crops of the whole object: the parts hidden or out of view painted from its 3D
    # points (instances.complete; settings in `completion`)
    complete: bool = False
    completion: dict = field(default_factory=dict)


@dataclass
class Result:
    instances: Instances
    crops: dict[int, list[tuple[int, np.ndarray]]]  # object id -> [(frame_id, RGBA)]
    points: dict[int, tuple[np.ndarray, np.ndarray]]  # object id -> (points, colors)
    stats: dict = field(default_factory=dict)  # nodes, pairs, edges, voxels...


def aggregate(
    tracks: Tracks,
    geom: Geometry,
    vocab: Vocabulary,
    to_keyframe: Callable[[np.ndarray], np.ndarray],
    keyframe_images: np.ndarray,
    source_frames: dict[int, np.ndarray],
    cfg: Config | None = None,
) -> Result:
    """tracks: SAM 3's detections with masks at the keyframe ids of ``geom``.
    to_keyframe: maps a source-size bool mask to the keyframe size (the same resize /
    crop stage A applied to the frames). keyframe_images: (N, h, w, 3) uint8, as saved
    by stage A. source_frames: full-resolution RGB frame per keyframe id, for crops.
    """
    from real2proc.instances.lift import LiftConfig, own
    from real2proc.instances.maskgraph import GraphConfig, cluster

    cfg = cfg or Config()
    kf_index = {int(f): i for i, f in enumerate(geom.frame_ids)}

    # keyframe masks per track, at keyframe size
    kf_masks: dict[int, dict[int, np.ndarray]] = defaultdict(dict)  # track -> keyframe idx -> mask
    for fid, by_track in tracks.masks.items():
        if fid not in kf_index:
            continue
        for t, m in by_track.items():
            km = to_keyframe(m)
            if km.any():
                kf_masks[t][kf_index[fid]] = km
    dets_by_track: dict[int, list[Detection]] = defaultdict(list)
    for d in tracks.detections:
        dets_by_track[d.track].append(d)

    conf = confidence_mask(geom, cfg.conf_keep)
    candidates, records, stats = cluster(kf_masks, dets_by_track, tracks.prompt, geom, conf,
                                         vocab, GraphConfig.from_dict(cfg.graph))  # fmt: skip
    lift_cfg = LiftConfig.from_dict(cfg.lift)
    candidates, dropped, lift_stats = own(
        candidates, geom, keyframe_images, conf, lift_cfg, cfg.num_crops, cfg.crop_min_angle
    )
    stats.update(lift_stats)
    objects, all_masks, crops, points = _build(candidates, tracks, geom, source_frames, cfg)
    inst = Instances(geom.frame_ids, geom.image_size, tracks.source_size, objects,
                     all_masks, dropped=dropped, tracks=records)  # fmt: skip
    return Result(inst, crops, points, stats)


def _build(candidates, tracks, geom, source_frames, cfg):
    """Objects, keyframe masks, crops and point clouds from candidates (members,
    dets, votes, generator, confidence, masks, frame_members, points, crop_frames)."""
    kf_ids = [int(i) for i in geom.frame_ids]
    h, w = geom.image_size
    if cfg.complete:
        from real2proc.instances.complete import CompleteConfig, complete_view

        complete_cfg = CompleteConfig.from_dict(cfg.completion)
    all_masks = np.zeros((len(candidates), geom.num_frames, h, w), dtype=bool)
    objects, crops, points = [], {}, {}
    for oid, c in enumerate(candidates):
        for i, m in c["masks"].items():
            all_masks[oid, i] = m
        best = {}  # keyframe id -> best score among its masks
        for d in c["dets"]:
            best[d.frame_id] = max(best.get(d.frame_id, 0.0), d.score)
        views = []
        for i, m in sorted(c["masks"].items()):
            fid = kf_ids[i]
            views.append(KeyframeView(fid, best.get(fid, 0.0), _box(m), float(m.mean())))

        pts, cols = c["points"]
        obj = ObjectInstance(
            id=oid,
            generator=c["generator"],
            confidence=round(c["confidence"], 4),
            votes={k: round(v, 6) for k, v in sorted(c["votes"].items(), key=lambda kv: -kv[1])},
            prompts=sorted({tracks.prompt[t] for t in c["members"]}),
            num_frames=len({d.frame_id for d in c["dets"]}),
            max_score=round(max(d.score for d in c["dets"]), 4),
            keyframes=views,
            num_points=len(pts),
        )
        if len(pts):
            obj.centroid = np.median(pts, axis=0).round(4).tolist()
            lo, hi = np.percentile(pts, [5, 95], axis=0)
            obj.extent = (hi - lo).round(4).tolist()
            obj.points = f"points/{oid}.ply"
            points[oid] = (pts, cols)

        crops[oid] = []
        for i in c["crop_frames"]:
            fid = kf_ids[i]
            src_mask = _union_source_mask(tracks, fid, c["frame_members"].get(fid, ()))
            if src_mask is None or fid not in source_frames:
                continue
            image = source_frames[fid]
            if cfg.complete and len(pts):
                image, src_mask, _, _ = complete_view(
                    image, src_mask, pts, cols, geom.depth[i], geom.intrinsics[i],
                    geom.extrinsics[i], complete_cfg,
                )  # fmt: skip
            crops[oid].append((fid, _crop_rgba(image, src_mask, cfg)))
            obj.crops.append(f"crops/{oid}/{fid:06d}.png")
        objects.append(obj)
    return objects, all_masks, crops, points


def write_result(scene_dir: str | Path, result: Result):
    """Write instances.json, masks.npz, crops/ and points/ into the scene directory."""
    import cv2

    scene_dir = Path(scene_dir)
    result.instances.save(scene_dir)
    for oid, items in result.crops.items():
        for fid, rgba in items:
            p = scene_dir / "crops" / str(oid) / f"{fid:06d}.png"
            p.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(p), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    for oid, (pts, cols) in result.points.items():
        save_ply(scene_dir / "points" / f"{oid}.ply", pts, cols)


def _box(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _union_source_mask(tracks: Tracks, fid: int, members) -> np.ndarray | None:
    by_track = tracks.masks.get(fid, {})
    ms = [by_track[t] for t in members if t in by_track]
    if not ms:
        return None
    return np.logical_or.reduce(ms)


def _crop_rgba(image: np.ndarray, mask: np.ndarray, cfg: Config) -> np.ndarray:
    """Square crop around the mask (plus margin), zero-padded at image edges, resized."""
    import cv2

    x0, y0, x1, y1 = _box(mask)
    side = max(x1 - x0, y1 - y0) * (1 + 2 * cfg.crop_margin)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = round(cx - side / 2), round(cy - side / 2)
    side = round(side)
    rgba = np.concatenate([image, (mask * 255).astype(np.uint8)[..., None]], axis=-1)
    out = np.zeros((side, side, 4), np.uint8)
    H, W = mask.shape
    sx0, sy0 = max(left, 0), max(top, 0)
    sx1, sy1 = min(left + side, W), min(top + side, H)
    out[sy0 - top : sy1 - top, sx0 - left : sx1 - left] = rgba[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (cfg.crop_size, cfg.crop_size), interpolation=cv2.INTER_AREA)
