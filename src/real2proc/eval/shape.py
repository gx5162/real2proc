"""Shape metrics between two meshes, as in DI-PCG's evaluation (CD, EMD, F-Score).

    pts_a = sample_surface(verts_a, tris_a, 10_000, rng)
    pts_b = sample_surface(verts_b, tris_b, 10_000, rng)
    shape_metrics(pts_a, pts_b, rng)   # pred, ground truth

DI-PCG does not state its point counts, normalization or F-Score threshold; ours:

- points: 10k area-weighted surface samples per mesh; EMD on a random 2048 of them
  (exact one-to-one matching, ``scipy.optimize.linear_sum_assignment``).
- normalization: ``"shape"`` scales each mesh on its own to a unit cube (largest bbox
  side 1, bbox centred at the origin), so only the shape counts; ``"size"`` centres
  each on its own bbox but scales both by the ground truth's, so wrong dimensions count
  too.
- CD: mean distance from each point to the nearest point of the other set, averaged
  over both directions (Euclidean, not squared). EMD: mean distance of the matched pairs.
- F-Score at threshold t: harmonic mean of precision (share of predicted points within
  t of the ground truth) and recall (the reverse).
"""

from __future__ import annotations

import numpy as np

NUM_POINTS = 10_000
EMD_POINTS = 2048
THRESHOLDS = (0.05, 0.1)
NORMALIZATIONS = ("shape", "size")


def sample_surface(verts, tris, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` points uniformly on a triangle mesh (verts [V, 3], tris [T, 3] int)."""
    v = np.asarray(verts, dtype=np.float64)[np.asarray(tris)]  # [T, 3, 3]
    area = np.linalg.norm(np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), axis=1) / 2
    if len(area) == 0 or area.sum() <= 0:
        raise ValueError("mesh has no surface")
    t = rng.choice(len(area), n, p=area / area.sum())
    r1, r2 = rng.random((2, n, 1))
    s = np.sqrt(r1)
    return (1 - s) * v[t, 0] + s * (1 - r2) * v[t, 1] + s * r2 * v[t, 2]


def _box(points):
    lo, hi = points.min(0), points.max(0)
    return (lo + hi) / 2, float((hi - lo).max())


def normalize(pred, gt, mode: str = "shape"):
    """(pred, gt) point sets after ``mode`` normalization (module docstring)."""
    if mode not in NORMALIZATIONS:
        raise ValueError(f"mode must be one of {NORMALIZATIONS}, got {mode!r}")
    (cp, sp), (cg, sg) = _box(pred), _box(gt)
    if mode == "size":
        sp = sg
    return (pred - cp) / sp, (gt - cg) / sg


def nearest(a, b) -> np.ndarray:
    """Distance from each point of ``a`` to its nearest point of ``b``."""
    from scipy.spatial import cKDTree

    return cKDTree(b).query(a, k=1)[0]


def chamfer(a, b) -> float:
    return float((nearest(a, b).mean() + nearest(b, a).mean()) / 2)


def f_score(a, b, t: float) -> float:
    """``a`` = prediction, ``b`` = ground truth."""
    precision = float((nearest(a, b) < t).mean())
    recall = float((nearest(b, a) < t).mean())
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def emd(a, b) -> float:
    """Mean distance under the best one-to-one matching (same number of points)."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    if len(a) != len(b):
        raise ValueError(f"EMD needs equal point counts, got {len(a)} and {len(b)}")
    d = cdist(a, b)
    rows, cols = linear_sum_assignment(d)
    return float(d[rows, cols].mean())


def shape_metrics(
    pred, gt, rng: np.random.Generator, modes=NORMALIZATIONS, thresholds=THRESHOLDS,
    emd_points: int = EMD_POINTS,
) -> dict:  # fmt: skip
    """{mode: {"cd", "emd", "f@<t>"...}} between surface samples ``pred`` and ``gt``."""
    out = {}
    for mode in modes:
        p, g = normalize(np.asarray(pred, float), np.asarray(gt, float), mode)
        k = min(emd_points, len(p), len(g))
        res = {
            "cd": chamfer(p, g),
            "emd": emd(
                p[rng.choice(len(p), k, replace=False)], g[rng.choice(len(g), k, replace=False)]
            ),
        }
        for t in thresholds:
            res[f"f@{t:g}"] = f_score(p, g, t)
        out[mode] = res
    return out


def param_mae(x, x_true, mask) -> float:
    """Masked mean absolute error in the model's encoded param space (as in training)."""
    x, x_true, mask = (np.asarray(v, dtype=np.float64) for v in (x, x_true, mask))
    return float((np.abs(x - x_true) * mask).sum() / mask.sum())
