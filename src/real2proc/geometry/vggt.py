"""VGGT wrapper: keyframes -> Geometry (cameras + depth).

Needs the ``vggt`` package (third_party/vggt, ``pip install -e``) and the VGGT-1B
checkpoint (README, "Model checkpoints"). Written against facebookresearch/vggt at
a288dd0. Only the camera and depth heads are built; the point-map and tracking heads
are skipped (point maps come from depth + cameras, tracking from SAM 3).

The model sees resized and center-cropped frames, so ``predict`` also returns those
exact frames as uint8. They are the keyframes to save: intrinsics and depth are only
valid at that size.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from real2proc.io.geometry import Geometry, to_first_camera_frame

DEFAULT_CHECKPOINT = "data/checkpoints/vggt/model.pt"
WIDTH = 518  # VGGT's training resolution
PATCH = 14


def input_shape(height: int, width: int) -> tuple[int, int, int]:
    """(resize height, crop height, width) VGGT uses for a frame of this size.

    Same as ``vggt.utils.load_fn.load_and_preprocess_images(mode="crop")``: width
    becomes 518, height keeps the aspect ratio rounded to a multiple of 14, then is
    center-cropped to at most 518 (portrait video loses its top and bottom).
    """
    resized = round(height * (WIDTH / width) / PATCH) * PATCH
    return resized, min(resized, WIDTH), WIDTH


def mask_to_model(mask: np.ndarray) -> np.ndarray:
    """(H, W) bool mask at source-frame size -> bool mask at the model's keyframe size.

    Same resize + center crop as ``preprocess``; area resampling, then a pixel is in
    the mask if at least half of it was covered.
    """
    import cv2

    resized, h, w = input_shape(*mask.shape[:2])
    top = (resized - h) // 2
    m = cv2.resize(mask.astype(np.float32), (w, resized), interpolation=cv2.INTER_AREA)
    return m[top : top + h] >= 0.5


def preprocess(images):
    """RGB uint8 frames (all the same size) -> (tensor (N, 3, h, w) in [0, 1], uint8 (N, h, w, 3))."""
    import torch
    from PIL import Image

    if len({im.shape for im in images}) != 1:
        raise ValueError("all frames must have the same size")
    resized, h, w = input_shape(*images[0].shape[:2])
    top = (resized - h) // 2
    frames = np.stack(
        [
            np.asarray(
                Image.fromarray(im).convert("RGB").resize((w, resized), Image.Resampling.BICUBIC)
            )[top : top + h]
            for im in images
        ]
    )
    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    return tensor, frames


class VGGT:
    """Frozen VGGT-1B. ``predict(frame_ids, images)`` -> (Geometry, processed frames)."""

    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str = "cuda"):
        import torch
        from vggt.models.vggt import VGGT as _Model

        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"VGGT checkpoint not found: {checkpoint} (see README, 'Model checkpoints')"
            )
        self.device = device
        self.model = _Model(enable_point=False, enable_track=False).eval()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        bad = [k for k in unexpected if not k.startswith(("point_head.", "track_head."))]
        if missing or bad:
            raise RuntimeError(f"checkpoint mismatch: missing {missing[:5]}, unexpected {bad[:5]}")
        self.model.to(device)
        # bf16 on Ampere and newer, as in VGGT's README
        major = torch.cuda.get_device_capability()[0] if device.startswith("cuda") else 0
        self.dtype = torch.bfloat16 if major >= 8 else torch.float16

    def predict(self, frame_ids, images) -> tuple[Geometry, np.ndarray]:
        """frame_ids (N,), images [N x (H, W, 3) uint8] from one video.

        Returns the Geometry (world = first keyframe's camera) and the (N, h, w, 3)
        uint8 frames the model saw, which match the Geometry's image_size.
        """
        import torch
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        tensor, frames = preprocess(images)
        hw = frames.shape[1:3]
        with torch.no_grad(), torch.autocast("cuda", dtype=self.dtype):
            pred = self.model(tensor.to(self.device))
        extrinsics, intrinsics = pose_encoding_to_extri_intri(pred["pose_enc"], hw)

        def np0(x):  # drop the batch dim of 1
            return x[0].detach().float().cpu().numpy()

        depth = np0(pred["depth"])
        if depth.ndim == 4:  # (N, h, w, 1)
            depth = depth[..., 0]
        geom = Geometry(
            frame_ids=np.asarray(frame_ids),
            image_size=hw,
            intrinsics=np0(intrinsics),
            extrinsics=to_first_camera_frame(np0(extrinsics)),
            depth=depth,
            depth_conf=np0(pred["depth_conf"]),
        )
        return geom, frames
