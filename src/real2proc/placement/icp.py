"""Fit an exported asset to an object's points (stage D): yaw and position, with one
scale for all three axes set by the measured height, so the asset keeps its proportions
(``Config.fit_scale``: or no scale, or a fitted stretch per axis).

    mesh = load_urdf_mesh("outputs/scenes/kitchen/assets/3/cabinet.urdf")
    fit = fit_asset(mesh, points_upright, box)    # box from placement.obb.fit_box
    fit.matrix                                    # (4, 4) asset frame -> upright frame

The asset is placed as ``x = R_z(yaw) @ (scale * (q - b)) + t``: q a point of the asset
(its URDF frame, metres, +z up, every joint at 0 = doors and drawers closed), b the
centre of the asset's bounding-box bottom, t where b goes. t_z is held at the box's
bottom: 0 for objects on the floor, else the lowest point seen (the cameras look down
on most things, so that is where an object rests; a fit free in z grows hidden
undersides down to whatever is below).

ICP runs from four starts (the box yaw + 0, 90, 180, 270 degrees; the box cannot tell
them apart) and keeps the one that explains the points best. Each step matches every
observed point to the nearest point of the asset's surface and solves a damped
Gauss-Newton step on the point-to-plane distances, dropping the worst matches.

Only observed points pull on the mesh, never the reverse: the cameras saw one side of
each object, and its back must not count as a miss. That is also why the size is not
fitted by default: asset surface with no points near it costs nothing, so a fitted
size only grows (``fit_scale: axes``, where a weak prior on the log scales holds it
back, and not enough). The default takes it from the one dimension the points pin
down: height, from the floor (or the lowest point seen) to the top. A height scale can
still blow up an asset of the wrong proportions (a flat cooktop fitted to a 1 m range
doubles its footprint), so the longer side of its footprint may not exceed
``footprint_slack`` times the longer side of the box seen; the shorter side is no
limit, since the cameras often see only an object's front, and its depth is a guess.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from real2proc.placement.obb import Box

SCALE_MODES = ("uniform", "none", "axes")


@dataclass(frozen=True)
class Config:
    max_points: int = 4000  # observed points used (random subset)
    mesh_samples: int = 8000  # points sampled on the asset surface
    iterations: int = 40
    # size: "uniform" one scale for all three axes, the measured height over the asset's
    # (proportions kept; not fitted), "none" the size stage C predicted, "axes" a fitted
    # stretch per axis (distorts handles and legs; with points on one face it can grow
    # unchecked along that face)
    fit_scale: str = "uniform"
    # uniform: allowed range of the scale (None: no limit, the measured height decides)
    height_scale_bounds: tuple[float, float] | None = None
    # uniform: the asset's longer footprint side is at most this times the box's (None:
    # no limit)
    footprint_slack: float | None = 1.5
    # pose: False = yaw and x, y (upright, bottom held at the box's); True = all six
    # (roll, pitch, yaw, x, y, z), from the same starts
    free_pose: bool = False
    trim: float = 0.15  # fraction of worst matches dropped each step
    point_weight: float = 0.1  # point-to-point term, relative to point-to-plane
    damping: float = 1e-3  # Levenberg-Marquardt, relative to the diagonal
    max_step: float = 0.1  # metres of translation per step
    inlier_dist: float = 0.02  # metres; also the residual std in the scale prior
    scale_prior_std: float = 0.5  # in log scale, around the asset's own proportions
    max_aspect_change: float = 2.0  # start: per-axis scale within x/÷ this of the median
    scale_bounds: tuple[float, float] = (0.2, 5.0)  # per-axis scale vs the predicted asset
    ambiguous_ratio: float = 1.1  # second-best start scores within this factor: ambiguous
    seed: int = 0

    def __post_init__(self):
        if self.fit_scale not in SCALE_MODES:
            raise ValueError(f"fit_scale {self.fit_scale!r} not in {SCALE_MODES}")

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        for k in ("scale_bounds", "height_scale_bounds"):
            if d.get(k) is not None:
                d[k] = tuple(d[k])
        return cls(**d)


# ------------------------------------------------------------------ URDF -> mesh


def _origin(el) -> np.ndarray:
    """(4, 4) from an <origin xyz rpy> element (URDF: fixed-axis roll, pitch, yaw)."""
    T = np.eye(4)
    if el is None:
        return T
    xyz = [float(v) for v in el.get("xyz", "0 0 0").split()]
    r, p, y = (float(v) for v in el.get("rpy", "0 0 0").split())
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    T[:3, :3] = Rz @ Ry @ Rx
    T[:3, 3] = xyz
    return T


def urdf_visuals(path: str | Path) -> list[tuple[Path, np.ndarray]]:
    """(mesh file, (4, 4) mesh -> URDF root frame) for every visual mesh of a URDF at
    rest (every joint at 0: doors and drawers closed)."""
    path = Path(path)
    root = ET.parse(path).getroot()
    links = {link.get("name"): link for link in root.findall("link")}
    children: dict[str, list] = {}
    child_names = set()
    for j in root.findall("joint"):
        parent, child = j.find("parent").get("link"), j.find("child").get("link")
        children.setdefault(parent, []).append((child, _origin(j.find("origin"))))
        child_names.add(child)
    roots = [n for n in links if n not in child_names]

    poses = {}
    stack = [(n, np.eye(4)) for n in roots]
    while stack:
        name, T = stack.pop()
        poses[name] = T
        stack.extend((c, T @ origin) for c, origin in children.get(name, []))

    out = []
    for name, link in links.items():
        for vis in link.findall("visual"):
            mesh_el = vis.find("geometry/mesh")
            if mesh_el is None:
                continue
            S = np.eye(4)
            if mesh_el.get("scale"):
                S[:3, :3] = np.diag([float(v) for v in mesh_el.get("scale").split()])
            T = poses[name] @ _origin(vis.find("origin")) @ S
            out.append((path.parent / mesh_el.get("filename"), T))
    return out


def load_urdf_mesh(path: str | Path):
    """Every visual mesh of a URDF, merged, at rest (every joint at 0), in the URDF's
    root frame -> trimesh.Trimesh (geometry only)."""
    import trimesh

    parts = []
    for mesh_path, T in urdf_visuals(path):
        m = trimesh.load(mesh_path, force="mesh", process=False)
        if len(m.faces) == 0:
            continue
        m.apply_transform(T)
        parts.append(trimesh.Trimesh(m.vertices, m.faces, process=False))
    if not parts:
        raise ValueError(f"{path}: no visual meshes")
    return trimesh.util.concatenate(parts)


# ------------------------------------------------------------------ ICP


def _rz(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _exp_so3(w: np.ndarray) -> np.ndarray:
    """Rotation by the vector ``w`` (axis * angle, radians)."""
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


@dataclass
class Fit:
    yaw: float  # radians
    scale: np.ndarray  # (3,) along the asset's own x, y, z
    translation: np.ndarray  # (3,) where the asset's bottom centre goes
    anchor: np.ndarray  # (3,) the asset's bottom centre in its own frame (b)
    on_floor: bool
    score: float  # mean point-to-surface distance, capped (metres; lower is better)
    inliers: float  # fraction of points within inlier_dist of the surface
    rms: float  # of the kept (trimmed) point-to-plane residuals, metres
    start: int  # which quarter turn won (0-3)
    scores: list[float] = field(default_factory=list)  # every start's score
    ambiguous: bool = False  # another start scored almost as well
    scale_limit: str = ""  # uniform: what set the scale ("height" or "footprint")
    rotation: np.ndarray | None = None  # (3, 3) free_pose: the full rotation (else R_z(yaw))

    @property
    def R(self) -> np.ndarray:
        return _rz(self.yaw) if self.rotation is None else self.rotation

    @property
    def tilt_deg(self) -> float:
        """Angle between the asset's up axis and the vertical."""
        return float(np.degrees(np.arccos(np.clip(self.R[2, 2], -1.0, 1.0))))

    @property
    def matrix(self) -> np.ndarray:
        """(4, 4) affine, asset frame -> upright frame: x = R S (q - b) + t."""
        A = np.eye(4)
        A[:3, :3] = self.R @ np.diag(self.scale)
        A[:3, 3] = self.translation - A[:3, :3] @ self.anchor
        return A

    def to_dict(self) -> dict:
        def r(a, n=5):
            return [round(float(v), n) for v in a]

        return {
            "matrix": [r(row, 6) for row in self.matrix],
            "yaw_deg": round(float(np.degrees(self.yaw)) % 360.0, 3),
            "scale": r(self.scale),
            "translation": r(self.translation),
            "on_floor": bool(self.on_floor),
            "score": round(self.score, 5),
            "inliers": round(self.inliers, 4),
            "rms": round(self.rms, 5),
            "start": self.start,
            "scores": r(self.scores),
            "ambiguous": bool(self.ambiguous),
            "scale_limit": self.scale_limit,
            "tilt_deg": round(self.tilt_deg, 3),
        }


def _surface(mesh, n: int, seed: int):
    import trimesh

    pts, face = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts), np.asarray(mesh.face_normals[face])


def _place(q, nq, R, scale, t):
    """Asset surface points and normals posed by rotation R (3, 3), scale and t."""
    x = (q * scale) @ R.T + t
    n = (nq / scale) @ R.T  # normals: inverse transpose of R S
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    return x, n


def _score(p, x, cfg: Config):
    from scipy.spatial import cKDTree

    d, _ = cKDTree(x).query(p)
    return float(np.minimum(d, 5 * cfg.inlier_dist).mean()), float((d <= cfg.inlier_dist).mean())


def _shape_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric mean nearest-neighbour distance between two point sets."""
    from scipy.spatial import cKDTree

    return float((cKDTree(b).query(a)[0].mean() + cKDTree(a).query(b)[0].mean()) / 2)


def _icp(p, q, nq, R, scale, t, prior, cfg: Config):
    """Damped Gauss-Newton over (yaw, tx, ty, [log sx, log sy, log sz]), or with
    ``free_pose`` (rx, ry, rz, tx, ty, tz, [...]), on trimmed point-to-plane residuals,
    plus a weak point-to-point term: point-to-plane alone lets the mesh slide freely
    along a face when one face is all the points show. R (3, 3) is updated by small
    rotations about the upright axes, applied on the left."""
    from scipy.spatial import cKDTree

    lo, hi = np.log(cfg.scale_bounds[0]), np.log(cfg.scale_bounds[1])
    w_prior = (cfg.inlier_dist / cfg.scale_prior_std) ** 2  # prior in units of residual^2
    w_pt = np.sqrt(cfg.point_weight)
    rot_axes = [0, 1, 2] if cfg.free_pose else [2]
    free_t = [0, 1, 2] if cfg.free_pose else [0, 1]  # else the bottom stays (see fit_asset)
    nr = len(rot_axes)
    rms = np.inf
    for _ in range(cfg.iterations):
        x, n = _place(q, nq, R, scale, t)
        _, idx = cKDTree(x).query(p)
        xm, nm = x[idx], n[idx]
        r = np.einsum("ij,ij->i", nm, p - xm)  # point-to-plane residuals
        keep = np.abs(r) <= np.quantile(np.abs(r), 1.0 - cfg.trim)
        pk, xm, nm, r, qm = p[keep], xm[keep], nm[keep], r[keep], q[idx[keep]]
        rms = float(np.sqrt(np.mean(r**2)))

        # d x / d params for every kept match: [M, 3, P]
        dx = [np.cross(np.eye(3)[a], xm - t) for a in rot_axes]  # rotations
        dx += [np.broadcast_to(np.eye(3)[k], xm.shape) for k in free_t]  # translation
        if cfg.fit_scale == "axes":
            dx += [np.outer(scale[k] * qm[:, k], R[:, k]) for k in range(3)]  # log scales
        dx = np.stack(dx, axis=2)
        J = np.concatenate([np.einsum("ij,ijk->ik", nm, dx), w_pt * dx.reshape(-1, dx.shape[2])])
        res = np.concatenate([r, w_pt * (pk - xm).ravel()])
        logs = np.log(scale)
        H = J.T @ J
        g = J.T @ res
        ns = 3 if cfg.fit_scale == "axes" else 0  # otherwise the size is held fixed
        if ns:  # scale prior: (log s - prior) / std, in residual units
            H[-ns:, -ns:] += w_prior * np.eye(ns)
            g[-ns:] -= w_prior * (logs[:ns] - prior[:ns])
        H += cfg.damping * np.diag(np.diag(H)) + 1e-9 * np.eye(len(H))
        delta = np.linalg.solve(H, g)

        w = np.zeros(3)
        w[rot_axes] = np.clip(delta[:nr], -np.radians(10), np.radians(10))
        nt = len(free_t)
        step = np.linalg.norm(delta[nr : nr + nt])
        if step > cfg.max_step:
            delta[nr : nr + nt] *= cfg.max_step / step
        R = _exp_so3(w) @ R
        t = t.copy()
        t[free_t] += delta[nr : nr + nt]
        if ns:
            scale = np.exp(np.clip(logs + np.clip(delta[-ns:], -0.2, 0.2), lo, hi))
        if np.abs(delta).max() < 1e-5:
            break
    return R, scale, t, rms


def _place_rigidly(p, q, nq, R, scale, t0, prior, bsize, msize, cfg: Config):
    """Yaw and position at a fixed size, from the box centre and from positions shifted
    back along each horizontal asset axis the box does not fill. Points of one seen
    side put the box centre on that side, not inside the object; from there ICP
    settles with the side through the asset's middle. -> (R, scale, t, rms) of the
    best."""
    rigid = replace(cfg, fit_scale="none")
    shifts = []
    for a in (0, 1):
        gap = (scale[a] * msize[a] - bsize[a]) / 2
        shifts.append([0.0, gap, -gap] if gap > 2 * cfg.inlier_dist else [0.0])
    best = None
    for da in shifts[0]:
        for db in shifts[1]:
            t = t0 + R @ np.array([da, db, 0.0])
            r, s, t, rms = _icp(p, q, nq, R, scale, t, prior, rigid)
            score = _score(p, _place(q, nq, r, s, t)[0], cfg)[0]
            if best is None or score < best[0]:
                best = (score, r, s, t, rms)
    return best[1:]


def fit_asset(mesh, points: np.ndarray, box: Box, cfg: Config | None = None) -> Fit:
    """Place ``mesh`` (asset frame) on ``points`` (N, 3, upright frame) starting from
    ``box``; see the module docstring."""
    cfg = cfg or Config()
    rng = np.random.default_rng(cfg.seed)
    p = np.asarray(points, dtype=np.float64)
    if len(p) > cfg.max_points:
        p = p[rng.choice(len(p), cfg.max_points, replace=False)]

    lo, hi = mesh.bounds
    anchor = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    q, nq = _surface(mesh, cfg.mesh_samples, cfg.seed)
    q = q - anchor
    msize = np.maximum(hi - lo, 1e-3)

    # the asset's own proportions, at the box's overall size: the scale prior
    starts = []
    # uniform: the measured height over the asset's, the one size the points pin down (the
    # floor is known and tops are seen); fitted freely, a scale only grows, since asset
    # surface without points costs nothing
    height_scale = box.size[2] / msize[2]
    if cfg.height_scale_bounds is not None:
        height_scale = float(np.clip(height_scale, *cfg.height_scale_bounds))
    scale_limit = "height"
    if cfg.footprint_slack is not None:
        cap = cfg.footprint_slack * box.size[:2].max() / msize[:2].max()
        if cap < height_scale:
            height_scale, scale_limit = max(cap, cfg.scale_bounds[0]), "footprint"
    for k in range(4):
        yaw = box.yaw + k * np.pi / 2
        bsize = box.size[[0, 1, 2]] if k % 2 == 0 else box.size[[1, 0, 2]]
        ratios = bsize / msize
        med = np.median(ratios)
        s0 = np.clip(ratios, med / cfg.max_aspect_change, med * cfg.max_aspect_change)
        med = np.clip(med, *cfg.scale_bounds)
        s0 = {"axes": np.clip(s0, *cfg.scale_bounds),
              "uniform": np.full(3, height_scale),
              "none": np.ones(3)}[cfg.fit_scale]  # fmt: skip
        t0 = np.array([box.center[0], box.center[1], box.bottom])
        starts.append((_rz(yaw), s0, t0, np.full(3, np.log(med)), bsize))

    results = []
    for k, (R, s0, t0, prior, bsize) in enumerate(starts):
        if cfg.fit_scale == "none" or cfg.fit_scale == "uniform":  # size fixed: pose only
            R, scale, t, rms = _place_rigidly(p, q, nq, R, s0, t0, prior, bsize, msize, cfg)
        else:
            R, scale, t, rms = _icp(p, q, nq, R, s0, t0, prior, cfg)
        x, _ = _place(q, nq, R, scale, t)
        score, inliers = _score(p, x, cfg)
        results.append((score, k, R, scale, t, inliers, rms, x))

    scores = [r[0] for r in results]
    results.sort(key=lambda r: r[0])
    score, k, R, scale, t, inliers, rms, x = results[0]
    # ambiguous: another start fits almost as well but puts the asset somewhere else
    # (a symmetric asset turned by 180 degrees is the same shape: not ambiguous)
    ambiguous = any(
        r[0] <= cfg.ambiguous_ratio * max(score, 1e-9)
        and _shape_distance(x, r[7]) > 2 * cfg.inlier_dist
        for r in results[1:]
    )
    return Fit(
        yaw=float(np.arctan2(R[1, 0], R[0, 0])),
        scale=scale,
        translation=t,
        anchor=anchor,
        on_floor=box.on_floor,
        score=score,
        inliers=inliers,
        rms=rms,
        start=k,
        scores=scores,
        ambiguous=bool(ambiguous),
        scale_limit=scale_limit if cfg.fit_scale == "uniform" else "",
        rotation=R if cfg.free_pose else None,
    )
