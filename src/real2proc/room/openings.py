"""Doors and windows in the room's walls (numpy only).

Every stage B object found as a door or window is in a wall. In the upright frame
(metres, +z up, floor at z = 0), per object:

1. **Its wall.** The wall of the room's outline (``Room.edges``: a box wall, or a
   notch's), seen or not, closest to the median of its points. No wall moves.
2. **Its extent.** The ``low_percentile``..``high_percentile`` of its points along that
   wall and in z. A door starts at the floor; the opening stays inside the wall.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from real2proc.io.room import Edge, Opening, Room

KINDS = ("door", "window")


@dataclass
class Config:
    min_points: int = 50
    # extent of the points along the wall and in z: these percentiles
    low_percentile: float = 2.0
    high_percentile: float = 98.0
    # an opening is at least this wide and tall
    min_size: float = 0.2

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown opening settings: {sorted(unknown)}")
        return cls(**d)


def wall_distance(room: Room, side: str, points: np.ndarray, position: float | None = None):
    """(P,) distance of upright points in front of the inside face of the wall on
    ``side`` (into the room), at ``position`` (default: the box wall's); negative
    behind it."""
    axis = "xy".index(side[1])
    x = (points[:, :2] @ room.pose()[:2, :2])[:, axis]
    pos = room.wall(side).position if position is None else position
    return pos - x if side[0] == "+" else x - pos


def edge_distance(room: Room, edge: Edge, point: np.ndarray) -> float:
    """Distance of an upright point from a wall's face, past its ends counting too."""
    xy = point[:2] @ room.pose()[:2, :2]
    k = room.along(edge.side)
    across = float(wall_distance(room, edge.side, point[None], edge.position)[0])
    past = max(edge.start - xy[k], xy[k] - edge.end, 0.0)
    return float(np.hypot(across, past))


def locate(
    room: Room, object_id: int, kind: str, points: np.ndarray, cfg: Config, num_views: int = 0
) -> tuple[Opening | None, str]:
    """(the opening in the closest wall, "") or (None, why not) for one door or window
    object, from its upright points; ``num_views``: keyframes it was seen in."""
    if kind not in KINDS:
        raise ValueError(f"kind {kind!r} not in {KINDS}")
    if len(points) < cfg.min_points:
        return None, f"too few points ({len(points)})"
    edge = min(room.edges(), key=lambda e: edge_distance(room, e, np.median(points, axis=0)))
    side = edge.side
    dist = float(np.median(wall_distance(room, side, points, edge.position)))
    along = (points[:, :2] @ room.pose()[:2, :2])[:, room.along(side)]
    lo, hi = cfg.low_percentile, cfg.high_percentile
    start, end = np.percentile(along, [lo, hi])
    bottom, top = np.percentile(points[:, 2], [lo, hi])
    if kind == "door":
        bottom = 0.0
    start, end = max(start, edge.start), min(end, edge.end)
    bottom, top = max(bottom, 0.0), min(top, room.height)
    if min(end - start, top - bottom) < cfg.min_size:
        return None, f"too small in wall {side} ({end - start:.2f} x {top - bottom:.2f} m)"
    opening = Opening(object_id, kind, side, float(start), float(end), float(bottom),
                      float(top), num_views, round(dist, 3), float(edge.position))  # fmt: skip
    return opening, ""
