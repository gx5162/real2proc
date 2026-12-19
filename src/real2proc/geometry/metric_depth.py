"""Metric scale from a single-image metric depth model (MoGe-2), compared with VGGT.

MoGe-2 predicts depth in metres from one image, having learned the size of things from
many images. VGGT's depth is in arbitrary units but consistent across keyframes. Per
keyframe, the median over pixels of their ratio is one guess of metres per VGGT unit:

    s_t = median over pixels of D_moge(t) / D_vggt(t)

and the median over keyframes is the scene's. MoGe-2 is given VGGT's focal length for
each keyframe: a single-image model's depth scales with the focal length it assumes,
and its own guess is several percent off. Only pixels VGGT is confident about
(``conf_keep``) and that MoGe-2 puts within ``min_depth``..``max_depth`` count.

    ratios = frame_ratios(geom.depth, geom.depth_conf, moge_depth, cfg)

On three ARKitScenes scans this was within 1-6% of the true scale (the size priors of
camera height and ceiling height: 5-10%). The weights (microsoft/moge-2-vitl-normal)
are CC BY-NC-SA 4.0: non-commercial use only.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

MODEL = "microsoft/moge-2-vitl-normal"


@dataclass
class Config:
    enabled: bool = True
    model: str = MODEL
    device: str = "cuda"
    # pixels used: the most confident conf_keep of VGGT's pixels (over all keyframes),
    # at a metric depth from min_depth to max_depth metres
    conf_keep: float = 0.5
    min_depth: float = 0.3
    max_depth: float = 8.0
    # a keyframe with fewer such pixels gives no guess
    min_pixels: int = 2000

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown metric_depth settings: {sorted(unknown)}")
        return cls(**d)


def predict(images, intrinsics: np.ndarray, cfg: Config) -> np.ndarray:
    """(K, H, W) depth in metres of the keyframes (K x (H, W, 3) uint8, at the
    resolution of ``intrinsics`` (K, 3, 3)), each with its own horizontal field of view."""
    import torch
    from moge.model.v2 import MoGeModel

    model = MoGeModel.from_pretrained(cfg.model).to(cfg.device).eval()
    out = []
    for img, K in zip(images, intrinsics):
        w = img.shape[1]
        fov_x = float(np.degrees(2 * np.arctan(w / 2 / K[0, 0])))
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div(255)
        with torch.no_grad():
            d = model.infer(x.to(cfg.device), fov_x=fov_x, apply_mask=False)["depth"]
        out.append(d.float().cpu().numpy())
    del model
    if cfg.device.startswith("cuda"):
        torch.cuda.empty_cache()
    return np.stack(out)


def frame_ratios(
    depth: np.ndarray, conf: np.ndarray, metric: np.ndarray, cfg: Config
) -> np.ndarray:
    """(K,) metres per VGGT unit from each keyframe (NaN: too few pixels), from VGGT's
    (K, H, W) ``depth`` and ``conf`` and the metric depth of the same pixels."""
    thr = np.quantile(conf, 1.0 - cfg.conf_keep)
    out = np.full(len(depth), np.nan)
    for t in range(len(depth)):
        d, m = depth[t], metric[t]
        ok = (conf[t] >= thr) & (d > 0) & np.isfinite(d) & np.isfinite(m)
        ok &= (m >= cfg.min_depth) & (m <= cfg.max_depth)
        if ok.sum() >= cfg.min_pixels:
            out[t] = float(np.median(m[ok] / d[ok]))
    return out


def spread(ratios: np.ndarray) -> float:
    """Relative spread of the keyframes' guesses: their interquartile range over the
    median, divided by 1.35 (a robust relative standard deviation)."""
    r = ratios[np.isfinite(ratios)]
    q1, med, q3 = np.percentile(r, [25, 50, 75])
    return float((q3 - q1) / 1.35 / med)
