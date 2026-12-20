"""What every placed object stands on: the floor or a furniture top (numpy + shapely).

Upright frame (metres, +z up, floor at z = 0). Scans rarely see the bottom of anything,
so furniture's box is extended down to the floor before fitting. Small items
(``small_generators``) stand on the floor or on the top of a placed support whose height
is closest to their lowest seen point; their box reaches down to it (at most
``max_extend``), and after fitting they slide wholly onto it (``slide_onto``).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from real2proc.placement.obb import Box
from real2proc.utils import strict_from_dict

SMALL = ["box", "lamp", "trash", "microwave", "toaster", "pepper_grinder", "soap_dispenser",
         "plier", "faucet", "stovetop"]  # fmt: skip
SUPPORTS = ["desk", "sidetable_desk", "dining_table", "coffee_table", "side_table", "tv_stand",
            "cabinet", "drawer", "bookcase", "large_shelf", "cell_shelf", "refrigerator",
            "dishwasher", "oven", "box"]  # fmt: skip


@dataclass
class Config:
    enabled: bool = True
    small_generators: list[str] = field(default_factory=lambda: list(SMALL))
    support_generators: list[str] = field(default_factory=lambda: list(SUPPORTS))
    # a surface from this far below an item's lowest seen point to this far above it
    below: float = 0.3
    above: float = 0.15
    # and under at least this fraction of the item's footprint
    min_overlap: float = 0.3
    # a surface is the top of an asset: its vertices within top_band of its highest
    top_band: float = 0.03
    # gap kept from a surface's edge when an item slides onto it; an item up to
    # overhang wider than the surface sits centred on it (boxes of one size stack)
    clearance: float = 0.01
    overhang: float = 0.05
    # a small item's box reaches down to its surface by at most this much (its bottom
    # was not seen); further, the item drops onto it at its own height
    max_extend: float = 0.3

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        return strict_from_dict(cls, d, "support")


@dataclass
class Surface:
    """The top of a placed asset: a rectangle at ``height``, centred at ``center``
    with its axes the rows of ``axes`` and half sizes ``half``."""

    id: int
    height: float
    center: np.ndarray  # (2,)
    axes: np.ndarray  # (2, 2)
    half: np.ndarray  # (2,)

    def polygon(self):
        import shapely

        c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * self.half
        return shapely.Polygon(self.center + c @ self.axes)


def surface(object_id: int, vertices: np.ndarray, cfg: Config) -> Surface:
    """The top of an asset from its (V, 3) placed vertices: the smallest rectangle
    around those within ``top_band`` of the highest."""
    import shapely

    top = float(vertices[:, 2].max())
    xy = vertices[vertices[:, 2] >= top - cfg.top_band, :2]
    rect = shapely.MultiPoint(xy).minimum_rotated_rectangle
    if rect.geom_type != "Polygon":  # a line or a point: a sliver
        rect = rect.buffer(1e-3)
    c = np.asarray(rect.exterior.coords)[:4]
    e0, e1 = c[1] - c[0], c[2] - c[1]
    n0, n1 = np.linalg.norm(e0), np.linalg.norm(e1)
    axes = np.array([e0 / max(n0, 1e-9), e1 / max(n1, 1e-9)])
    return Surface(object_id, top, c.mean(axis=0), axes, np.array([n0, n1]) / 2)


def rest_on(box: Box, base: float, max_extend: float = np.inf) -> Box:
    """``box`` reaching down to ``base``: its top stays (its bottom was not seen),
    unless that would keep less than half its height (it sank below the surface) or
    add more than ``max_extend`` to it: then it keeps its own height."""
    z0, z1 = box.bottom, box.bottom + box.size[2]
    keep_top = z1 - base >= 0.5 * (z1 - z0) and z0 - base <= max_extend
    top = z1 if keep_top else base + (z1 - z0)
    center = box.center.copy()
    center[2] = (base + top) / 2
    size = box.size.copy()
    size[2] = top - base
    return replace(box, center=center, size=size, on_floor=bool(base == 0.0))


def choose(xy: np.ndarray, bottom: float, surfaces: list[Surface], cfg: Config) -> Surface | None:
    """The surface an item with (N, 2) footprint points ``xy`` and lowest seen point
    ``bottom`` stands on, or None for the floor."""
    import shapely

    hull = shapely.MultiPoint(xy).convex_hull.buffer(0.01)
    best = None
    for s in surfaces:
        if not bottom - cfg.below <= s.height <= bottom + cfg.above:
            continue
        if hull.intersection(s.polygon()).area < cfg.min_overlap * hull.area:
            continue
        if best is None or abs(s.height - bottom) < abs(best.height - bottom):
            best = s
    return best


def slide_onto(vertices: np.ndarray, s: Surface, cfg: Config) -> np.ndarray | None:
    """(2,) horizontal move that puts an asset's (V, 3) placed vertices wholly on
    ``s`` (zero when they are); centred on it where it is up to ``overhang`` wider;
    None when it is wider still."""
    q = (vertices[:, :2] - s.center) @ s.axes.T
    lo, hi = q.min(axis=0), q.max(axis=0)
    limit = s.half - cfg.clearance
    shift = np.zeros(2)
    for a in range(2):
        if hi[a] - lo[a] > 2 * limit[a]:
            if hi[a] - lo[a] > 2 * s.half[a] + cfg.overhang:
                return None
            shift[a] = -(lo[a] + hi[a]) / 2
        elif lo[a] < -limit[a]:
            shift[a] = -limit[a] - lo[a]
        elif hi[a] > limit[a]:
            shift[a] = limit[a] - hi[a]
    return shift @ s.axes
