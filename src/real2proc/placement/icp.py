"""Fit an exported asset to an object's points (stage D): yaw, position and one uniform
scale set by the measured height, so the asset keeps its proportions.

    mesh = load_urdf_mesh("outputs/scenes/kitchen/assets/3/cabinet.urdf")
    fit = fit_asset(mesh, points_upright, box)    # box from placement.obb.fit_box
    fit.matrix                                    # (4, 4) asset frame -> upright frame

Placement is ``x = R_z(yaw) @ (scale * (q - b)) + t``: q in the asset's URDF frame (metres,
+z up, joints at 0), b its bounding-box bottom centre; t_z is held at the box bottom (the
cameras look down, so a z-free fit grows hidden undersides). ICP runs from the four
quarter turns of the box yaw. Only observed points pull on the mesh (unseen backs must not
count as misses), which is why size is not fitted: it would only grow. The height scale is
capped so the footprint's longer side is at most ``footprint_slack`` x the box's.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from real2proc.placement.obb import Box
from real2proc.utils import chamfer, rot_z, yaw_of

SCALE_MODES = ("uniform", "none")


@dataclass(frozen=True)
class Config:
    max_points: int = 4000  # observed points used (random subset)
    mesh_samples: int = 8000  # points sampled on the asset surface
    iterations: int = 40
    # "uniform": one scale, the measured height over the asset's; "none": stage C's size
    fit_scale: str = "uniform"
    # uniform: allowed range of the scale (None: no limit, the measured height decides)
    height_scale_bounds: tuple[float, float] | None = None
    # uniform: the asset's longer footprint side is at most this times the box's (None:
    # no limit)
    footprint_slack: float | None = 1.5
    trim: float = 0.15  # fraction of worst matches dropped each step
    point_weight: float = 0.1  # point-to-point term, relative to point-to-plane
    damping: float = 1e-3  # Levenberg-Marquardt, relative to the diagonal
    max_step: float = 0.1  # metres of translation per step
    inlier_dist: float = 0.02  # metres
    min_scale: float = 0.2  # floor for the footprint-capped scale
    ambiguous_ratio: float = 1.1  # second-best start scores within this factor: ambiguous
    seed: int = 0

    def __post_init__(self):
        if self.fit_scale not in SCALE_MODES:
            raise ValueError(f"fit_scale {self.fit_scale!r} not in {SCALE_MODES}")

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        d = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if d.get("height_scale_bounds") is not None:
            d["height_scale_bounds"] = tuple(d["height_scale_bounds"])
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

    @property
    def R(self) -> np.ndarray:
        return rot_z(self.yaw)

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


def _icp(p, q, nq, R, scale, t, cfg: Config):
    """Damped Gauss-Newton over (yaw, tx, ty) on trimmed point-to-plane residuals, plus a
    weak point-to-point term: point-to-plane alone lets the mesh slide along a face when
    one face is all the points show."""
    from scipy.spatial import cKDTree

    w_pt = np.sqrt(cfg.point_weight)
    rms = np.inf
    for _ in range(cfg.iterations):
        x, n = _place(q, nq, R, scale, t)
        _, idx = cKDTree(x).query(p)
        xm, nm = x[idx], n[idx]
        r = np.einsum("ij,ij->i", nm, p - xm)  # point-to-plane residuals
        keep = np.abs(r) <= np.quantile(np.abs(r), 1.0 - cfg.trim)
        pk, xm, nm, r = p[keep], xm[keep], nm[keep], r[keep]
        rms = float(np.sqrt(np.mean(r**2)))

        # d x / d (yaw, tx, ty) for every kept match: [M, 3, 3]
        dx = [np.cross(np.eye(3)[2], xm - t)]
        dx += [np.broadcast_to(np.eye(3)[k], xm.shape) for k in (0, 1)]
        dx = np.stack(dx, axis=2)
        J = np.concatenate([np.einsum("ij,ijk->ik", nm, dx), w_pt * dx.reshape(-1, 3)])
        res = np.concatenate([r, w_pt * (pk - xm).ravel()])
        H = J.T @ J
        H += cfg.damping * np.diag(np.diag(H)) + 1e-9 * np.eye(3)
        delta = np.linalg.solve(H, J.T @ res)

        step = np.linalg.norm(delta[1:])
        if step > cfg.max_step:
            delta[1:] *= cfg.max_step / step
        R = rot_z(np.clip(delta[0], -np.radians(10), np.radians(10))) @ R
        t = t.copy()
        t[:2] += delta[1:]
        if np.abs(delta).max() < 1e-5:
            break
    return R, t, rms


def _place_rigidly(p, q, nq, R, scale, t0, bsize, msize, cfg: Config):
    """ICP from the box centre and from positions shifted back along each horizontal
    asset axis the box does not fill: points of one seen side put the box centre on
    that side, not inside the object. -> (R, t, rms) of the best."""
    shifts = []
    for a in (0, 1):
        gap = (scale[a] * msize[a] - bsize[a]) / 2
        shifts.append([0.0, gap, -gap] if gap > 2 * cfg.inlier_dist else [0.0])
    best = None
    for da in shifts[0]:
        for db in shifts[1]:
            r, t, rms = _icp(p, q, nq, R, scale, t0 + R @ np.array([da, db, 0.0]), cfg)
            score = _score(p, _place(q, nq, r, scale, t)[0], cfg)[0]
            if best is None or score < best[0]:
                best = (score, r, t, rms)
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

    # the measured height is the one size the points pin down (floor known, top seen)
    height_scale = box.size[2] / msize[2]
    if cfg.height_scale_bounds is not None:
        height_scale = float(np.clip(height_scale, *cfg.height_scale_bounds))
    scale_limit = "height"
    if cfg.footprint_slack is not None:
        cap = cfg.footprint_slack * box.size[:2].max() / msize[:2].max()
        if cap < height_scale:
            height_scale, scale_limit = max(cap, cfg.min_scale), "footprint"
    scale = np.full(3, height_scale) if cfg.fit_scale == "uniform" else np.ones(3)

    t0 = np.array([box.center[0], box.center[1], box.bottom])
    results = []
    for k in range(4):  # the box cannot tell the four quarter turns apart
        bsize = box.size if k % 2 == 0 else box.size[[1, 0, 2]]
        R0 = rot_z(box.yaw + k * np.pi / 2)
        R, t, rms = _place_rigidly(p, q, nq, R0, scale, t0, bsize, msize, cfg)
        x, _ = _place(q, nq, R, scale, t)
        score, inliers = _score(p, x, cfg)
        results.append((score, k, R, t, inliers, rms, x))

    scores = [r[0] for r in results]
    results.sort(key=lambda r: r[0])
    score, k, R, t, inliers, rms, x = results[0]
    # ambiguous: another start fits almost as well but puts the asset somewhere else
    # (a symmetric asset turned by 180 degrees is the same shape: not ambiguous)
    ambiguous = any(
        r[0] <= cfg.ambiguous_ratio * max(score, 1e-9) and chamfer(x, r[6]) > 2 * cfg.inlier_dist
        for r in results[1:]
    )
    return Fit(
        yaw=yaw_of(R),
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
    )
