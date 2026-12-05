"""SAM 3 tracks + geometry -> object instances (numpy / OpenCV, no model).

1. Merge tracks that are the same object (found by two prompts): mean mask IoU over
   the keyframes where both are visible.
2. Vote the category: sum of score x mask area over all frames, per generator. An
   object whose vote goes to "ignore" (a look-alike prompt) is dropped.
3. Drop objects seen in too few frames or keyframes.
3b. Drop embedded parts: an object of a part category (a ``door``) whose mask lies
   inside a container's mask (a ``cabinet``) in most keyframes where both are seen is
   that container's door, not a room door (``embedded``). Kept in ``dropped``.
4. Object point cloud: eroded keyframe masks x depth confidence, back-projected,
   with outliers removed.
5. Crops: the best keyframes by size, truncation and viewing-angle diversity, cut
   from the full-resolution video frames as RGBA (alpha = mask).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from real2proc.geometry.unproject import confidence_mask, save_ply, unproject_depth
from real2proc.instances.vocabulary import IGNORE, Vocabulary
from real2proc.io.geometry import Geometry
from real2proc.io.instances import Instances, KeyframeView, ObjectInstance


@dataclass
class Detection:
    track: int  # SAM 3 object id
    frame_id: int
    score: float
    area: float  # mask area / image area
    box: list[float]  # [x0, y0, x1, y1], source-frame pixels


@dataclass
class Tracks:
    """What SAM 3 found in a video, independent of the model."""

    frame_ids: list[int]  # video frames that were processed
    source_size: tuple[int, int]  # (H, W) of the video frames
    prompt: dict[int, str] = field(default_factory=dict)  # track -> prompt that found it
    detections: list[Detection] = field(default_factory=list)
    masks: dict[int, dict[int, np.ndarray]] = field(default_factory=dict)  # frame -> track -> mask


@dataclass
class Config:
    merge_iou: float = 0.5
    min_frames: int = 5
    min_keyframes: int = 2
    num_crops: int = 6
    crop_min_angle: float = 15.0
    crop_size: int = 256
    crop_margin: float = 0.1
    erode_px: int = 3
    conf_keep: float = 0.7
    # part generator -> container generators it is dropped inside of
    embedded: dict = field(default_factory=lambda: {"door": [
        "cabinet", "drawer", "refrigerator", "dishwasher", "oven", "microwave"]})  # fmt: skip
    # inside: at least embedded_inside of its mask pixels within the container's mask, in
    # at least embedded_frames of the (at least embedded_min_keyframes) keyframes where
    # both are seen
    embedded_inside: float = 0.9
    embedded_frames: float = 0.8
    embedded_min_keyframes: int = 2


@dataclass
class Result:
    instances: Instances
    crops: dict[int, list[tuple[int, np.ndarray]]]  # object id -> [(frame_id, RGBA)]
    points: dict[int, tuple[np.ndarray, np.ndarray]]  # object id -> (points, colors)


def aggregate(
    tracks: Tracks,
    geom: Geometry,
    vocab: Vocabulary,
    to_keyframe: Callable[[np.ndarray], np.ndarray],
    keyframe_images: np.ndarray,
    source_frames: dict[int, np.ndarray],
    cfg: Config | None = None,
) -> Result:
    """tracks: SAM 3 output with masks at (at least) every keyframe id of ``geom``.
    to_keyframe: maps a source-size bool mask to the keyframe size (the same resize /
    crop stage A applied to the frames). keyframe_images: (N, h, w, 3) uint8, as saved
    by stage A. source_frames: full-resolution RGB frame per keyframe id, for crops.
    """
    cfg = cfg or Config()
    kf_ids = [int(i) for i in geom.frame_ids]
    kf_index = {f: i for i, f in enumerate(kf_ids)}

    # keyframe masks per track, at keyframe size
    kf_masks: dict[int, dict[int, np.ndarray]] = defaultdict(dict)  # track -> keyframe idx -> mask
    for fid, by_track in tracks.masks.items():
        if fid not in kf_index:
            continue
        for t, m in by_track.items():
            km = to_keyframe(m)
            if km.any():
                kf_masks[t][kf_index[fid]] = km

    groups = _merge_tracks(sorted(tracks.prompt), kf_masks, cfg.merge_iou)

    dets_by_track: dict[int, list[Detection]] = defaultdict(list)
    for d in tracks.detections:
        dets_by_track[d.track].append(d)

    conf = confidence_mask(geom, cfg.conf_keep)
    candidates = []
    for members in groups:
        dets = [d for t in members for d in dets_by_track[t]]
        if not dets:
            continue
        votes: dict[str, float] = defaultdict(float)
        for d in dets:
            votes[vocab.generator(tracks.prompt[d.track])] += d.score * d.area
        generator = max(votes, key=votes.get)
        if generator == IGNORE:
            continue
        masks = {}  # keyframe idx -> union mask
        for t in members:
            for i, m in kf_masks[t].items():
                masks[i] = masks[i] | m if i in masks else m
        num_frames = len({d.frame_id for d in dets})
        if num_frames < cfg.min_frames or len(masks) < cfg.min_keyframes:
            continue
        total = sum(votes.values())
        candidates.append(
            {
                "members": members,
                "dets": dets,
                "generator": generator,
                "votes": dict(votes),
                "confidence": votes[generator] / total if total > 0 else 0.0,
                "masks": masks,
                "weight": total,
            }
        )

    candidates.sort(key=lambda c: -c["weight"])
    candidates, dropped = _drop_embedded(candidates, cfg)
    h, w = geom.image_size
    all_masks = np.zeros((len(candidates), geom.num_frames, h, w), dtype=bool)
    objects, crops, points = [], {}, {}
    for oid, c in enumerate(candidates):
        for i, m in c["masks"].items():
            all_masks[oid, i] = m
        best = {}  # keyframe id -> best score among members
        for d in c["dets"]:
            if d.frame_id in kf_index:
                best[d.frame_id] = max(best.get(d.frame_id, 0.0), d.score)
        views = []
        for i, m in sorted(c["masks"].items()):
            fid = kf_ids[i]
            views.append(KeyframeView(fid, best.get(fid, 0.0), _box(m), float(m.mean())))

        pts, cols = _object_points(geom, keyframe_images, c["masks"], conf, cfg.erode_px)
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

        chosen = _choose_crop_frames(c["masks"], geom, obj.centroid, cfg)
        crops[oid] = []
        for i in chosen:
            fid = kf_ids[i]
            src_mask = _union_source_mask(tracks, fid, c["members"])
            if src_mask is None or fid not in source_frames:
                continue
            crops[oid].append((fid, _crop_rgba(source_frames[fid], src_mask, cfg)))
            obj.crops.append(f"crops/{oid}/{fid:06d}.png")
        objects.append(obj)

    inst = Instances(
        frame_ids=geom.frame_ids,
        image_size=geom.image_size,
        source_size=tracks.source_size,
        objects=objects,
        masks=all_masks,
        dropped=dropped,
    )
    return Result(inst, crops, points)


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


# --- steps --------------------------------------------------------------------------------


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def _merge_tracks(track_ids, kf_masks, merge_iou) -> list[list[int]]:
    """Union-find over tracks whose keyframe masks overlap (mean IoU on shared keyframes)."""
    parent = {t: t for t in track_ids}

    def find(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    for a_i, a in enumerate(track_ids):
        for b in track_ids[a_i + 1 :]:
            shared = set(kf_masks.get(a, {})) & set(kf_masks.get(b, {}))
            if not shared:
                continue
            iou = np.mean([_iou(kf_masks[a][i], kf_masks[b][i]) for i in shared])
            if iou >= merge_iou:
                parent[find(b)] = find(a)
    groups = defaultdict(list)
    for t in track_ids:
        groups[find(t)].append(t)
    return list(groups.values())


def embedded_in(part: dict, container: dict, cfg: Config) -> float | None:
    """Fraction of the keyframes both are seen in where at least ``embedded_inside`` of
    the part's mask is within the container's; None if they share too few keyframes.
    ``part`` / ``container``: {keyframe idx: bool mask}."""
    shared = [i for i in part if i in container and part[i].any()]
    if len(shared) < cfg.embedded_min_keyframes:
        return None
    inside = [(part[i] & container[i]).sum() / part[i].sum() >= cfg.embedded_inside
              for i in shared]  # fmt: skip
    return float(np.mean(inside))


def _drop_embedded(candidates: list[dict], cfg: Config) -> tuple[list[dict], list[dict]]:
    """(kept, dropped): parts (``cfg.embedded``) inside a kept container's masks."""
    kept, dropped = [], []
    containers = [c for c in candidates if any(c["generator"] in v for v in cfg.embedded.values())]
    for c in candidates:
        hosts = [h for h in containers if h is not c and h["generator"] in
                 cfg.embedded.get(c["generator"], [])]  # fmt: skip
        best = max(((embedded_in(c["masks"], h["masks"], cfg) or 0.0, h) for h in hosts),
                   key=lambda x: x[0], default=(0.0, None))  # fmt: skip
        if best[1] is not None and best[0] >= cfg.embedded_frames:
            dropped.append({"generator": c["generator"], "inside": best[1]["generator"],
                            "frames_inside": round(best[0], 3),
                            "num_keyframes": len(c["masks"]), "_host": best[1]})  # fmt: skip
        else:
            kept.append(c)
    # container ids are known only after numbering: record them by position
    for d in dropped:
        host = d.pop("_host")
        d["inside_id"] = next((i for i, k in enumerate(kept) if k is host), None)
    return kept, dropped


def _box(mask: np.ndarray) -> list[float]:
    ys, xs = np.nonzero(mask)
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def _object_points(geom, images, masks, conf, erode_px):
    """Back-project an object's eroded keyframe masks; drop outliers by distance."""
    import cv2

    kernel = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8) if erode_px > 0 else None
    pts, cols = [], []
    for i, m in masks.items():
        if kernel is not None:
            m = cv2.erode(m.astype(np.uint8), kernel).astype(bool)
        m = m & conf[i]
        if not m.any():
            continue
        world = unproject_depth(
            geom.depth[i : i + 1], geom.intrinsics[i : i + 1], geom.extrinsics[i : i + 1]
        )[0]
        pts.append(world[m])
        cols.append(images[i][m])
    if not pts:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8)
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    d = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
    med = np.median(d)
    mad = np.median(np.abs(d - med)) * 1.4826
    keep = d <= med + 3 * mad + 1e-9
    return pts[keep], cols[keep]


def _choose_crop_frames(masks, geom, centroid, cfg) -> list[int]:
    """Keyframe indices: greedy by quality, each at least crop_min_angle from those chosen."""
    quality = {}
    for i, m in masks.items():
        touches = m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()
        quality[i] = float(m.mean()) * (0.5 if touches else 1.0)
    order = sorted(quality, key=lambda i: -quality[i])
    if centroid is None:
        return order[: cfg.num_crops]
    centers = geom.camera_centers()
    dirs = {}
    for i in order:
        v = np.asarray(centroid) - centers[i]
        n = np.linalg.norm(v)
        dirs[i] = v / n if n > 0 else v
    cos_min = np.cos(np.radians(cfg.crop_min_angle))
    chosen = []
    for i in order:
        if len(chosen) == cfg.num_crops:
            break
        if all(float(dirs[i] @ dirs[j]) < cos_min for j in chosen):
            chosen.append(i)
    return chosen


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
