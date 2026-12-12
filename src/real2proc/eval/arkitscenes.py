"""Scene-level evaluation against ARKitScenes ground truth (3D boxes of furniture).

    gt = load_ground_truth("data/arkitscenes/scenes/42898849")   # prepare_arkitscenes.py
    res = evaluate_scene("outputs/scenes/arkit_42898849", gt, cfg)

ARKitScenes (Apple, github.com/apple/ARKitScenes, non-commercial license) gives per video
the camera path (``lowres_wide.traj``) and oriented 3D boxes (``obbAligned``) in one
metric, z-up world frame. Our scene has its own frame, so the first step aligns them:
our keyframe camera centres (upright frame of placements.json, metres) against the
ARKit camera centres at the same times, with a similarity transform (Umeyama). The
video's start time on the ARKit clock is not stored; it is searched (``time_offsets``).
The fitted scale is our scale error (ARKit's tracking is metric).

Boxes are compared in ARKit's frame: overlap = 3D IoU of the footprint polygons times
the vertical overlap (every ARKitScenes box is upright: max tilt 0.1 degrees in the
scenes we checked). Predictions and ground truth are matched one to one (Hungarian on
IoU), only within compatible classes (``classes`` in configs/eval_arkitscenes.yaml), at
each IoU threshold. Two predicted boxes per object: "asset" (the placed asset's box,
stage D) and "points" (the box of the object's points, before fitting an asset).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- ARKitScenes input

SKY_ROTATIONS = {"Up": None, "Left": "cw", "Right": "ccw", "Down": "180"}


def rotate_upright(image: np.ndarray, sky_direction: str) -> np.ndarray:
    """A raw ARKitScenes frame (sensor orientation) -> upright, given where the sky is
    in the raw frame (metadata.csv ``sky_direction``)."""
    if sky_direction not in SKY_ROTATIONS:
        raise ValueError(
            f"sky_direction must be one of {sorted(SKY_ROTATIONS)}, got {sky_direction!r}"
        )
    turn = SKY_ROTATIONS[sky_direction]
    if turn == "cw":  # sky on the left goes to the top
        return np.ascontiguousarray(np.rot90(image, k=-1))
    if turn == "ccw":
        return np.ascontiguousarray(np.rot90(image, k=1))
    if turn == "180":
        return np.ascontiguousarray(image[::-1, ::-1])
    return image


def read_traj(path) -> tuple[np.ndarray, np.ndarray]:
    """``lowres_wide.traj`` -> (timestamps [N] s, camera centres [N, 3] m). Each line is a
    world-to-camera pose: time, axis-angle rotation (rad), translation (m)."""
    from scipy.spatial.transform import Rotation

    rows = np.loadtxt(path, ndmin=2)
    R = Rotation.from_rotvec(rows[:, 1:4]).as_matrix()
    centres = -np.einsum("nji,nj->ni", R, rows[:, 4:7])  # -R^T t
    return rows[:, 0], centres


@dataclass
class Box:
    """Upright oriented box: ``center`` [3], ``size`` [3] along ``axes`` (rows, unit)."""

    label: str
    center: np.ndarray
    size: np.ndarray
    axes: np.ndarray = field(default_factory=lambda: np.eye(3))
    id: int | str | None = None

    def corners(self) -> np.ndarray:
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        return self.center + (signs * self.size / 2) @ self.axes

    def to_dict(self) -> dict:
        return {
            "id": self.id, "label": self.label, "center": np.round(self.center, 4).tolist(),
            "size": np.round(self.size, 4).tolist(), "axes": np.round(self.axes, 6).tolist(),
        }  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> Box:
        return cls(d["label"], np.asarray(d["center"], float), np.asarray(d["size"], float),
                   np.asarray(d["axes"], float), d.get("id"))  # fmt: skip


def annotation_boxes(path) -> list[Box]:
    """ARKitScenes ``<video>_3dod_annotation.json`` -> boxes (``obbAligned``, metres).
    Rows of ``normalizedAxes`` are the box axes, ``axesLengths`` the sizes along them
    (ARKitScenes' ``compute_box_3d``)."""
    out = []
    for o in json.loads(Path(path).read_text())["data"]:
        obb = o["segments"]["obbAligned"]
        out.append(Box(o["label"], np.asarray(obb["centroid"], float), np.asarray(obb["axesLengths"], float),
                       np.asarray(obb["normalizedAxes"], float).reshape(3, 3), o.get("uid")))  # fmt: skip
    return out


@dataclass
class GroundTruth:
    """A prepared scene (scripts/prepare_arkitscenes.py: ``gt.json`` + ``traj.txt``)."""

    video_id: str
    fps: float  # of the prepared video
    start: float  # ARKit time (s) assumed for the prepared video's first frame
    boxes: list[Box]
    traj_times: np.ndarray
    traj_centres: np.ndarray


def load_ground_truth(prepared_dir) -> GroundTruth:
    d = Path(prepared_dir)
    meta = json.loads((d / "gt.json").read_text())
    times, centres = read_traj(d / "traj.txt")
    return GroundTruth(meta["video_id"], meta["fps"], meta["start"],
                       [Box.from_dict(b) for b in meta["boxes"]], times, centres)  # fmt: skip


# ---------------------------------------------------------------- alignment


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Similarity (s, R, t) minimizing ||dst - (s R src + t)||^2 (Umeyama 1991)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(xd.T @ xs / len(src))
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    s = float(np.trace(np.diag(S) @ D) / xs.var(0).sum()) if with_scale else 1.0
    return s, R, mu_d - s * R @ mu_s


@dataclass
class Alignment:
    """Our upright frame (metres) -> ARKit's: p_gt = scale * R @ p + t."""

    scale: float
    R: np.ndarray
    t: np.ndarray
    time_offset: float  # s, added to the prepared video's start time
    rmse: float  # camera centres after alignment, metres (ARKit's)

    def apply(self, p):
        return self.scale * np.asarray(p, float) @ self.R.T + self.t

    def inverse(self, q):
        return (np.asarray(q, float) - self.t) @ self.R / self.scale

    @property
    def tilt_deg(self) -> float:
        """Angle between our up (+z) and ARKit's up (+z) after alignment: gravity error."""
        return float(np.degrees(np.arccos(np.clip(self.R[2, 2], -1, 1))))


def align(
    ours: np.ndarray, times: np.ndarray, gt: GroundTruth, offsets, with_scale=True
) -> Alignment:
    """Fit our camera centres [K, 3] (upright frame) at video times ``times`` [K] (s) to
    ARKit's path, for each start-time offset in ``offsets``; keep the best."""
    best = None
    for dt in offsets:
        tq = gt.start + times + dt
        if tq.min() < gt.traj_times[0] - 0.5 or tq.max() > gt.traj_times[-1] + 0.5:
            continue
        target = np.stack(
            [np.interp(tq, gt.traj_times, gt.traj_centres[:, k]) for k in range(3)], 1
        )
        s, R, t = umeyama(ours, target, with_scale)
        rmse = float(np.sqrt((((s * ours @ R.T + t) - target) ** 2).sum(1).mean()))
        if best is None or rmse < best.rmse:
            best = Alignment(s, R, t, float(dt), rmse)
    if best is None:
        raise ValueError("no time offset keeps the keyframes inside the ARKit trajectory")
    return best


# ---------------------------------------------------------------- boxes


def _footprint(corners):
    from shapely.geometry import MultiPoint

    return MultiPoint([tuple(c) for c in corners[:, :2]]).convex_hull


def iou_3d(a_corners: np.ndarray, b_corners: np.ndarray) -> float:
    """IoU of two upright boxes given by their corners [8, 3]: footprint polygon
    intersection x vertical overlap. Exact for upright boxes (a tilted box is treated
    as its upright bounding prism)."""
    fa, fb = _footprint(a_corners), _footprint(b_corners)
    za, zb = (
        (a_corners[:, 2].min(), a_corners[:, 2].max()),
        (b_corners[:, 2].min(), b_corners[:, 2].max()),
    )
    h = max(0.0, min(za[1], zb[1]) - max(za[0], zb[0]))
    inter = fa.intersection(fb).area * h
    union = fa.area * (za[1] - za[0]) + fb.area * (zb[1] - zb[0]) - inter
    return float(inter / union) if union > 0 else 0.0


def box_from_corners(label, corners, id=None) -> Box:
    """Upright box (yaw only) through corners [8, 3]: minimum-area footprint rectangle,
    vertical extent of the corners."""
    rect = _footprint(corners).minimum_rotated_rectangle
    xy = np.asarray(rect.exterior.coords)[:4]
    e1, e2 = xy[1] - xy[0], xy[2] - xy[1]
    l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
    a1 = np.array([*e1 / max(l1, 1e-12), 0.0])
    a2 = np.array([*e2 / max(l2, 1e-12), 0.0])
    lo, hi = corners[:, 2].min(), corners[:, 2].max()
    center = np.array([*xy.mean(0), (lo + hi) / 2])
    return Box(label, center, np.array([l1, l2, hi - lo]), np.stack([a1, a2, [0, 0, 1.0]]), id)


def yaw_error_deg(a: Box, b: Box) -> float:
    """Angle between the boxes' footprint axes, modulo 90 degrees (box axes carry no
    front: ARKitScenes' don't), in [0, 45]."""
    ya = np.arctan2(a.axes[0, 1], a.axes[0, 0])
    yb = np.arctan2(b.axes[0, 1], b.axes[0, 0])
    d = np.degrees(ya - yb) % 90
    return float(min(d, 90 - d))


def size_error(pred: Box, gt: Box) -> float:
    """Mean relative error of height and of the sorted footprint sides (sorting removes
    the 90 degree axis ambiguity)."""
    p = np.r_[np.sort(pred.size[:2]), pred.size[2]]
    g = np.r_[np.sort(gt.size[:2]), gt.size[2]]
    return float(np.mean(np.abs(p - g) / np.maximum(g, 1e-6)))


def match(preds: list[Box], gts: list[Box], allowed, threshold: float):
    """One-to-one matches (pred index, gt index, iou) with IoU >= threshold, maximizing
    total IoU; ``allowed(pred_label, gt_label)`` says which classes may match."""
    from scipy.optimize import linear_sum_assignment

    if not preds or not gts:
        return []
    iou = np.zeros((len(preds), len(gts)))
    pc = [p.corners() for p in preds]
    gc = [g.corners() for g in gts]
    for i, p in enumerate(preds):
        for j, g in enumerate(gts):
            if allowed(p.label, g.label):
                iou[i, j] = iou_3d(pc[i], gc[j])
    rows, cols = linear_sum_assignment(-iou)
    return [
        (int(i), int(j), float(iou[i, j]))
        for i, j in zip(rows, cols, strict=True)
        if iou[i, j] >= threshold
    ]


# ---------------------------------------------------------------- our scene


def keyframe_times(frame_ids, fps: float) -> np.ndarray:
    return np.asarray(frame_ids, float) / fps


def _asset_bounds(meta: dict):
    """Asset-frame AABB from an exported asset's metadata.json: articulated assets
    (Infinigen's exporter) write ``bounding_box``, static ones (procgen.export)
    ``bbox_min`` / ``bbox_max``."""
    if "bounding_box" in meta:
        return np.asarray(meta["bounding_box"]["min"], float), np.asarray(
            meta["bounding_box"]["max"], float
        )
    return np.asarray(meta["bbox_min"], float), np.asarray(meta["bbox_max"], float)


def predicted_boxes(scene_dir) -> dict[str, list[Box]]:
    """{"asset": boxes of the placed assets, "points": boxes of the objects' points},
    in the upright frame of placements.json (metres). Label = generator name."""
    scene = Path(scene_dir)
    pl = json.loads((scene / "placements.json").read_text())
    out = {"asset": [], "points": []}
    for o in pl["objects"]:
        meta = scene / Path(o["asset"]).parent / "metadata.json"
        if meta.is_file():
            lo, hi = _asset_bounds(json.loads(meta.read_text()))
            local = np.array(
                [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
            )
            M = np.asarray(o["matrix"], float)
            out["asset"].append(
                box_from_corners(o["generator"], local @ M[:3, :3].T + M[:3, 3], o["id"])
            )
        b = o.get("box")
        if b:
            yaw = np.radians(b["yaw_deg"])
            axes = np.array(
                [[np.cos(yaw), np.sin(yaw), 0], [-np.sin(yaw), np.cos(yaw), 0], [0, 0, 1.0]]
            )
            out["points"].append(
                Box(
                    o["generator"],
                    np.asarray(b["center"], float),
                    np.asarray(b["size"], float),
                    axes,
                    o["id"],
                )
            )
    return out


def seen_boxes(boxes: list[Box], to_ours, geometry, upright, depth_tol: float = 0.1) -> list[bool]:
    """Whether each GT box is seen in at least one keyframe: one of its centre and 8
    corners (pulled 20% towards the centre) projects inside the image, in front of the
    camera and not behind our depth by more than ``depth_tol`` (relative)."""
    Ui = np.linalg.inv(upright)
    seen = []
    for b in boxes:
        pts = np.vstack([b.center, b.center + 0.8 * (b.corners() - b.center)])
        pw = to_ours(pts) @ Ui[:3, :3].T + Ui[:3, 3]  # geometry world, model units
        ok = False
        for k in range(geometry.num_frames):
            E, K = geometry.extrinsics[k], geometry.intrinsics[k]
            pc = pw @ E[:, :3].T + E[:, 3]
            front = pc[:, 2] > 1e-6
            if not front.any():
                continue
            uv = pc[front] @ K.T
            u, v = uv[:, 0] / uv[:, 2], uv[:, 1] / uv[:, 2]
            h, w = geometry.image_size
            inside = (u >= 0) & (u <= w - 1) & (v >= 0) & (v <= h - 1)
            if not inside.any():
                continue
            ui, vi = np.round(u[inside]).astype(int), np.round(v[inside]).astype(int)
            d = geometry.depth[k][vi, ui]
            if ((pc[front][inside, 2] <= d * (1 + depth_tol)) | (d <= 0)).any():
                ok = True
                break
        seen.append(ok)
    return seen


# ---------------------------------------------------------------- one scene


@dataclass
class EvalConfig:
    classes: dict  # ARKit label -> list of generators that count as that object
    thresholds: tuple = (0.25, 0.5)
    time_offsets: tuple = tuple(np.round(np.arange(-1.5, 1.51, 0.05), 3))
    depth_tol: float = 0.1

    @classmethod
    def load(cls, path) -> EvalConfig:
        import yaml

        d = yaml.safe_load(Path(path).read_text())
        cfg = cls(classes={k: list(v) for k, v in d["classes"].items()})
        if "thresholds" in d:
            cfg.thresholds = tuple(d["thresholds"])
        if "time_offsets" in d:
            lo, hi, step = d["time_offsets"]
            cfg.time_offsets = tuple(np.round(np.arange(lo, hi + step / 2, step), 4))
        if "depth_tol" in d:
            cfg.depth_tol = float(d["depth_tol"])
        return cfg

    def allowed(self, generator: str, label: str) -> bool:
        return generator in self.classes.get(label, ())

    @property
    def generators(self) -> set[str]:
        return {g for v in self.classes.values() for g in v}


def evaluate_scene(scene_dir, gt: GroundTruth, cfg: EvalConfig) -> dict:
    """Metrics of one pipeline output against its ground truth (module docstring)."""
    from real2proc.io.geometry import Geometry

    scene = Path(scene_dir)
    geo = Geometry.load(scene / "geometry.npz")
    upright = np.asarray(json.loads((scene / "placements.json").read_text())["upright"], float)
    ours = geo.camera_centers() @ upright[:3, :3].T + upright[:3, 3]
    times = keyframe_times(geo.frame_ids, gt.fps)
    sim = align(ours, times, gt, cfg.time_offsets, with_scale=True)
    rigid = align(ours, times, gt, [sim.time_offset], with_scale=False)

    gts = [b for b in gt.boxes if b.label in cfg.classes]
    seen = seen_boxes(gts, sim.inverse, geo, upright, cfg.depth_tol)
    preds = predicted_boxes(scene)
    out = {
        "scene": scene.name,
        "video_id": gt.video_id,
        "alignment": {
            "scale": sim.scale,
            "scale_error": abs(sim.scale - 1),
            "tilt_deg": sim.tilt_deg,
            "camera_rmse_m": sim.rmse,
            "camera_rmse_metric_m": rigid.rmse,
            "time_offset_s": sim.time_offset,
        },
        "gt": [{**b.to_dict(), "seen": s} for b, s in zip(gts, seen, strict=True)],
        "unsupported_gt": sorted({b.label for b in gt.boxes if b.label not in cfg.classes}),
        "results": {},
    }
    for variant, frame in (("aligned", sim), ("metric", rigid)):
        for kind, boxes in preds.items():
            evaluated = [b for b in boxes if b.label in cfg.generators]
            moved = [box_from_corners(b.label, frame.apply(b.corners()), b.id) for b in evaluated]
            res = {"num_pred": len(moved), "num_gt": len(gts), "num_gt_seen": int(sum(seen)),
                   "ignored_pred": sorted({b.label for b in boxes if b.label not in cfg.generators})}  # fmt: skip
            for th in cfg.thresholds:
                pairs = match(moved, gts, cfg.allowed, th)
                res[f"@{th:g}"] = {
                    "matches": [
                        {"pred": moved[i].id, "generator": moved[i].label, "gt": gts[j].label, "gt_index": j,
                         "iou": round(iou, 4), "center_err_m": float(np.linalg.norm(moved[i].center - gts[j].center)),
                         "size_err": size_error(moved[i], gts[j]), "yaw_err_deg": yaw_error_deg(moved[i], gts[j])}
                        for i, j, iou in pairs
                    ],
                }  # fmt: skip
            out["results"][f"{variant}/{kind}"] = res
    return out


# ---------------------------------------------------------------- summary


def summarize(scene_results: list[dict], cfg: EvalConfig) -> dict:
    """Totals over scenes: per ARKit class and overall, for every result variant and IoU
    threshold: recall (of all GT and of seen GT), precision, and the mean IoU, centre,
    size and yaw errors of the matches."""
    out = {}
    variants = sorted({k for r in scene_results for k in r["results"]})
    for variant in variants:
        for th in cfg.thresholds:
            key = f"{variant}@{th:g}"
            rows = {}
            for label in [*cfg.classes, "ALL"]:
                n_gt = n_seen = tp = tp_seen = n_pred = 0
                errs = {"iou": [], "center_err_m": [], "size_err": [], "yaw_err_deg": []}
                for r in scene_results:
                    res = r["results"][variant]
                    gts = r["gt"]
                    pick = [i for i, g in enumerate(gts) if label in ("ALL", g["label"])]
                    n_gt += len(pick)
                    n_seen += sum(gts[i]["seen"] for i in pick)
                    ms = [m for m in res[f"@{th:g}"]["matches"] if label in ("ALL", m["gt"])]
                    tp += len(ms)
                    tp_seen += sum(gts[m["gt_index"]]["seen"] for m in ms)
                    for m in ms:
                        for k, values in errs.items():
                            values.append(m[k])
                    if label == "ALL":
                        n_pred += res["num_pred"]
                row = {"gt": n_gt, "gt_seen": n_seen, "matched": tp,
                       "recall": tp / n_gt if n_gt else None,
                       "recall_seen": tp_seen / n_seen if n_seen else None}  # fmt: skip
                if label == "ALL":
                    row["pred"] = n_pred
                    row["precision"] = tp / n_pred if n_pred else None
                row.update({k: float(np.mean(v)) if v else None for k, v in errs.items()})
                rows[label] = row
            out[key] = rows
    out["alignment"] = {r["scene"]: r["alignment"] for r in scene_results}
    return out
