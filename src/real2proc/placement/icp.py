"""Fit an exported asset to an object's points (stage D): yaw, position and size.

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
each object, and its back must not count as a miss. Size along a direction the points
do not constrain (the depth of a cabinet seen from the front) is held near the
asset's own proportions by a prior on the log scales.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from real2proc.placement.obb import Box


@dataclass(frozen=True)
class Config:
    max_points: int = 4000  # observed points used (random subset)
    mesh_samples: int = 8000  # points sampled on the asset surface
    iterations: int = 40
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

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "scale_bounds" in d:
            d["scale_bounds"] = tuple(d["scale_bounds"])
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

    @property
    def matrix(self) -> np.ndarray:
        """(4, 4) affine, asset frame -> upright frame: x = R S (q - b) + t."""
        A = np.eye(4)
        A[:3, :3] = _rz(self.yaw) @ np.diag(self.scale)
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
        }


def _surface(mesh, n: int, seed: int):
    import trimesh

    pts, face = trimesh.sample.sample_surface(mesh, n, seed=seed)
    return np.asarray(pts), np.asarray(mesh.face_normals[face])


def _place(q, nq, yaw, scale, t):
    R = _rz(yaw)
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


def _icp(p, q, nq, yaw, scale, t, prior, cfg: Config):
    """Damped Gauss-Newton over (yaw, tx, ty, [tz], log sx, log sy, log sz) on trimmed
    point-to-plane residuals, plus a weak point-to-point term: point-to-plane alone
    lets the mesh slide freely along a face when one face is all the points show."""
    from scipy.spatial import cKDTree

    lo, hi = np.log(cfg.scale_bounds[0]), np.log(cfg.scale_bounds[1])
    w_prior = (cfg.inlier_dist / cfg.scale_prior_std) ** 2  # prior in units of residual^2
    w_pt = np.sqrt(cfg.point_weight)
    ez = np.array([0.0, 0.0, 1.0])
    free_t = [0, 1]  # the bottom stays where it is (see fit_asset)
    rms = np.inf
    for _ in range(cfg.iterations):
        x, n = _place(q, nq, yaw, scale, t)
        _, idx = cKDTree(x).query(p)
        xm, nm = x[idx], n[idx]
        r = np.einsum("ij,ij->i", nm, p - xm)  # point-to-plane residuals
        keep = np.abs(r) <= np.quantile(np.abs(r), 1.0 - cfg.trim)
        pk, xm, nm, r, qm = p[keep], xm[keep], nm[keep], r[keep], q[idx[keep]]
        rms = float(np.sqrt(np.mean(r**2)))

        # d x / d params for every kept match: [M, 3, P]
        R = _rz(yaw)
        dx = [np.cross(ez, xm - t)]  # yaw
        dx += [np.broadcast_to(np.eye(3)[k], xm.shape) for k in free_t]  # translation
        dx += [np.outer(scale[k] * qm[:, k], R[:, k]) for k in range(3)]  # log scale
        dx = np.stack(dx, axis=2)
        J = np.concatenate([np.einsum("ij,ijk->ik", nm, dx), w_pt * dx.reshape(-1, dx.shape[2])])
        res = np.concatenate([r, w_pt * (pk - xm).ravel()])
        logs = np.log(scale)
        H = J.T @ J
        g = J.T @ res
        # scale prior: (log s - prior) / std, in the same units as the residuals
        H[-3:, -3:] += w_prior * np.eye(3)
        g[-3:] -= w_prior * (logs - prior)
        H += cfg.damping * np.diag(np.diag(H)) + 1e-9 * np.eye(len(H))
        delta = np.linalg.solve(H, g)

        delta[0] = np.clip(delta[0], -np.radians(10), np.radians(10))
        nt = len(free_t)
        step = np.linalg.norm(delta[1 : 1 + nt])
        if step > cfg.max_step:
            delta[1 : 1 + nt] *= cfg.max_step / step
        delta[-3:] = np.clip(delta[-3:], -0.2, 0.2)
        yaw += delta[0]
        t = t.copy()
        t[free_t] += delta[1 : 1 + nt]
        scale = np.exp(np.clip(logs + delta[-3:], lo, hi))
        if np.abs(delta).max() < 1e-5:
            break
    return yaw, scale, t, rms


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
    for k in range(4):
        yaw = box.yaw + k * np.pi / 2
        bsize = box.size[[0, 1, 2]] if k % 2 == 0 else box.size[[1, 0, 2]]
        ratios = bsize / msize
        med = np.median(ratios)
        s0 = np.clip(ratios, med / cfg.max_aspect_change, med * cfg.max_aspect_change)
        s0 = np.clip(s0, *cfg.scale_bounds)
        t0 = np.array([box.center[0], box.center[1], box.bottom])
        starts.append((yaw, s0, t0, np.full(3, np.log(np.clip(med, *cfg.scale_bounds)))))

    results = []
    for k, (yaw, s0, t0, prior) in enumerate(starts):
        yaw, scale, t, rms = _icp(p, q, nq, yaw, s0, t0, prior, cfg)
        x, _ = _place(q, nq, yaw, scale, t)
        score, inliers = _score(p, x, cfg)
        results.append((score, k, yaw, scale, t, inliers, rms, x))

    scores = [r[0] for r in results]
    results.sort(key=lambda r: r[0])
    score, k, yaw, scale, t, inliers, rms, x = results[0]
    # ambiguous: another start fits almost as well but puts the asset somewhere else
    # (a symmetric asset turned by 180 degrees is the same shape: not ambiguous)
    ambiguous = any(
        r[0] <= cfg.ambiguous_ratio * max(score, 1e-9)
        and _shape_distance(x, r[7]) > 2 * cfg.inlier_dist
        for r in results[1:]
    )
    return Fit(
        yaw=float(yaw),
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
    )
