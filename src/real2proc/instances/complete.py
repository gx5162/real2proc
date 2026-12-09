"""A photo of the whole object: the parts hidden or out of view filled in from 3D (numpy /
OpenCV).

A crop from one keyframe shows only what that view sees: a chair in front of the desk
hides its legs, the image edge cuts the bed. The object's 3D points (``instances.lift``,
fused from every keyframe) know the rest. ``complete_view`` keeps the photo wherever
the object is seen and paints the object's points only where it is not:

1. The object's points are drawn into the full-resolution frame (small discs, the
   nearest wins), on a canvas that extends past the image edge: the object's whole
   silhouette from this camera.
2. Each silhouette pixel is
   - **seen**: inside SAM 3's mask (or a hole in it): the photo;
   - **hidden**: the scene's depth there is nearer than the object's by more than
     ``depth_tol`` (something stands in front): the points;
   - **out of view**: past the image edge: the points;
   - otherwise left out (the points' smear around the object's outline, where the
     photo shows what is behind it).
   The gaps between discs are closed first (``close_px``).
3. The painted colours are matched to the photo's (per channel, from the pixels where
   both see the object).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


@dataclass
class CompleteConfig:
    # a silhouette pixel is hidden when the scene's depth there is nearer than the
    # object's by more than this (relative; the scan's smear is a few %)
    depth_tol: float = 0.08
    # disc radius of a point, in keyframe (model) pixels (scaled to the frame's size)
    point_px: float = 0.8
    # gaps up to this many frame pixels are closed
    close_px: int = 7
    # the canvas extends at most this fraction of the image size past each edge
    max_extend: float = 0.6

    @classmethod
    def from_dict(cls, d: dict) -> CompleteConfig:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown complete settings: {sorted(unknown)}")
        return cls(**d)


def source_intrinsics(K: np.ndarray, source_size: tuple[int, int]) -> np.ndarray:
    """Keyframe (model-size) intrinsics -> intrinsics of the full-resolution frame,
    undoing stage A's resize and center crop (``geometry.vggt.input_shape``)."""
    from real2proc.geometry.vggt import input_shape

    H, W = source_size
    resized, _h, w = input_shape(H, W)
    top = (resized - _h) // 2
    sx, sy = W / w, H / resized
    # model pixel (u, v) <-> resized pixel (u, v + top); pixel centers at integers
    A = np.array([[sx, 0, 0.5 * (sx - 1)], [0, sy, sy * top + 0.5 * (sy - 1)], [0, 0, 1]])
    return A @ np.asarray(K, np.float64)


def _splat(u, v, z, colors, radius, shape):
    """Draw points as discs (nearest wins) -> (rgb (H, W, 3), depth (H, W), inf = empty)."""
    H, W = shape
    zbuf = np.full(H * W, np.inf)
    rgb = np.zeros((H * W, 3), np.uint8)
    r = int(np.ceil(radius))
    ui, vi = np.rint(u).astype(np.int64), np.rint(v).astype(np.int64)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy > radius * radius + 1e-9:
                continue
            uu, vv = ui + dx, vi + dy
            ok = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
            idx, zz, cc = vv[ok] * W + uu[ok], z[ok], colors[ok]
            order = np.lexsort((zz, idx))
            idx, zz, cc = idx[order], zz[order], cc[order]
            first = np.ones(len(idx), bool)
            first[1:] = idx[1:] != idx[:-1]
            idx, zz, cc = idx[first], zz[first], cc[first]
            win = zz < zbuf[idx]
            zbuf[idx[win]] = zz[win]
            rgb[idx[win]] = cc[win]
    return rgb.reshape(H, W, 3), zbuf.reshape(H, W)


def complete_view(
    frame: np.ndarray,
    mask: np.ndarray,
    points: np.ndarray,
    colors: np.ndarray,
    depth: np.ndarray,
    K: np.ndarray,
    E: np.ndarray,
    cfg: CompleteConfig | None = None,
):
    """frame (H, W, 3) uint8 full-resolution RGB, mask (H, W) bool: SAM 3's mask of the
    object there. points (P, 3) world, colors (P, 3) uint8: the object's 3D points.
    depth (h, w): the keyframe's depth (model size); K (3, 3) its intrinsics (model
    size), E (3, 4) world-to-camera.

    -> (rgb (Hc, Wc, 3) uint8, alpha (Hc, Wc) bool, filled (Hc, Wc) bool, offset (x, y)):
    a canvas covering the image and the object's silhouette past its edges; ``offset``
    is the image's top-left corner on it; ``filled`` marks pixels painted from 3D."""
    import cv2
    from scipy import ndimage

    cfg = cfg or CompleteConfig()
    H, W = mask.shape
    h, w = depth.shape
    Ks = source_intrinsics(K, (H, W))
    cam = points.astype(np.float64) @ E[:, :3].T + E[:, 3]
    front = cam[:, 2] > 1e-6
    cam, cols = cam[front], colors[front]
    z = cam[:, 2]
    u = Ks[0, 0] * cam[:, 0] / z + Ks[0, 2]
    v = Ks[1, 1] * cam[:, 1] / z + Ks[1, 2]

    # canvas: the image plus the silhouette past its edges (robust extent, capped)
    if len(u):
        lo_u, hi_u = np.percentile(u, [1, 99])
        lo_v, hi_v = np.percentile(v, [1, 99])
    else:
        lo_u, hi_u, lo_v, hi_v = 0, W - 1, 0, H - 1
    ext_u, ext_v = cfg.max_extend * W, cfg.max_extend * H
    x0 = int(np.floor(max(min(lo_u, 0), -ext_u)))
    y0 = int(np.floor(max(min(lo_v, 0), -ext_v)))
    x1 = int(np.ceil(min(max(hi_u, W - 1), W - 1 + ext_u)))
    y1 = int(np.ceil(min(max(hi_v, H - 1), H - 1 + ext_v)))
    Hc, Wc = y1 - y0 + 1, x1 - x0 + 1
    ox, oy = -x0, -y0  # image (0, 0) on the canvas

    radius = max(1.0, cfg.point_px * W / w)
    render, zobj = _splat(u + ox, v + oy, z, cols, radius, (Hc, Wc))
    # close the gaps between discs: a gap pixel takes the nearest disc's colour and depth
    drawn = np.isfinite(zobj)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.close_px, cfg.close_px))
    sil = cv2.morphologyEx(drawn.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
    if (sil & ~drawn).any():
        _, (iy, ix) = ndimage.distance_transform_edt(~drawn, return_indices=True)
        gap = sil & ~drawn
        render[gap] = render[iy[gap], ix[gap]]
        zobj[gap] = zobj[iy[gap], ix[gap]]

    in_img = np.zeros((Hc, Wc), bool)
    in_img[oy : oy + H, ox : ox + W] = True
    seen = np.zeros((Hc, Wc), bool)
    seen[oy : oy + H, ox : ox + W] = ndimage.binary_fill_holes(mask)

    # scene depth at every image pixel of the canvas (nearest keyframe pixel)
    inv = np.linalg.inv(np.array([[Ks[0, 0], 0, Ks[0, 2]], [0, Ks[1, 1], Ks[1, 2]], [0, 0, 1]]))
    Km = np.asarray(K, np.float64)
    ys, xs = np.nonzero(sil & in_img & ~seen)
    px = np.stack([xs - ox, ys - oy, np.ones_like(xs)], 0).astype(np.float64)
    m = Km @ (inv @ px)  # same ray, keyframe pixel
    mu = np.clip(np.rint(m[0] / m[2]).astype(int), 0, w - 1)
    mv = np.clip(np.rint(m[1] / m[2]).astype(int), 0, h - 1)
    d = depth[mv, mu]
    hidden = np.zeros((Hc, Wc), bool)
    hidden[ys, xs] = np.isfinite(d) & (d > 0) & (d < zobj[ys, xs] * (1 - cfg.depth_tol))
    outside = sil & ~in_img
    fill = hidden | outside

    # colours of the painted pixels matched to the photo (where both see the object)
    canvas = np.zeros((Hc, Wc, 3), np.uint8)
    canvas[oy : oy + H, ox : ox + W] = frame
    both = sil & seen
    paint = render.astype(np.float64)
    if both.sum() >= 50:
        src, dst = paint[both], canvas[both].astype(np.float64)
        scale = dst.std(0) / np.maximum(src.std(0), 1e-6)
        paint = (paint - src.mean(0)) * np.clip(scale, 0.5, 2.0) + dst.mean(0)
    canvas[fill] = np.clip(paint[fill], 0, 255).astype(np.uint8)
    return canvas, seen | fill, fill & ~seen, (ox, oy)
