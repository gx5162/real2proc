"""SAM 3 video wrapper (Hugging Face ``transformers``): frames + text prompts -> Tracks.

Needs ``transformers`` with SAM 3 (>= 5.x; see pyproject's ``instances`` extra) and
access to the gated ``facebook/sam3`` checkpoint (README, "Model checkpoints").
Written against transformers 5.25.1.

Every prompt is detected and tracked in one pass. Each SAM 3 object belongs to the
prompt that found it; objects of different prompts may overlap (the same cabinet found
as "cabinet" and "cupboard"), which ``aggregate`` merges.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from real2proc.instances.aggregate import Detection, Tracks

DEFAULT_MODEL = "data/checkpoints/sam3"


class Sam3Tracker:
    def __init__(self, model: str = DEFAULT_MODEL, device: str = "cuda"):
        """model: a local folder (``hf download facebook/sam3 --local-dir ...``) or a
        Hugging Face id, which downloads into the Hugging Face cache."""
        import torch
        from transformers import Sam3VideoModel, Sam3VideoProcessor

        path = Path(model)
        local = path.is_absolute() or path.parts[0] in ("data", ".", "..")
        if local and not (path / "config.json").is_file():
            raise FileNotFoundError(
                f"no SAM 3 checkpoint in {model} (see README, 'Model checkpoints')"
            )
        self.device = device
        self.dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = Sam3VideoModel.from_pretrained(model).to(device, dtype=self.dtype).eval()
        self.processor = Sam3VideoProcessor.from_pretrained(model)

    def track(
        self,
        frames: list[np.ndarray],
        frame_ids,
        prompts: list[str],
        keep_masks_for=(),
        min_score: float = 0.0,
        progress: bool = True,
    ) -> Tracks:
        """Detect and track every prompt through ``frames`` (RGB uint8, in video order).

        frame_ids: the video frame index of each frame. Full-resolution masks are kept
        only for frame ids in ``keep_masks_for`` (the keyframes); every other frame
        keeps only score, box and area. Detections below ``min_score`` are dropped.
        """
        import torch

        frame_ids = [int(i) for i in frame_ids]
        if len(frame_ids) != len(frames):
            raise ValueError("frames and frame_ids differ in length")
        keep = {int(i) for i in keep_masks_for}
        h, w = frames[0].shape[:2]

        session = self.processor.init_video_session(
            video=frames,
            inference_device=self.device,
            processing_device="cpu",
            video_storage_device="cpu",  # frames stay in RAM, not on the GPU
            dtype=self.dtype,
        )
        self.processor.add_text_prompt(session, prompts)

        tracks = Tracks(frame_ids=frame_ids, source_size=(h, w))
        with torch.inference_mode():
            for out in self.model.propagate_in_video_iterator(
                inference_session=session, show_progress_bar=progress
            ):
                r = self.processor.postprocess_outputs(session, out)
                fid = frame_ids[out.frame_idx]
                for prompt, ids in r["prompt_to_obj_ids"].items():
                    for oid in ids:
                        tracks.prompt.setdefault(int(oid), prompt)
                obj_ids = r["object_ids"].tolist()
                scores = r["scores"].float().cpu().numpy()
                boxes = r["boxes"].float().cpu().numpy()
                masks = r["masks"]
                for k, oid in enumerate(obj_ids):
                    if scores[k] < min_score:
                        continue
                    m = masks[k]
                    area = float(m.float().mean())
                    if area == 0:
                        continue
                    tracks.detections.append(
                        Detection(int(oid), fid, float(scores[k]), area, boxes[k].tolist())
                    )
                    if fid in keep:
                        tracks.masks.setdefault(fid, {})[int(oid)] = m.cpu().numpy().astype(bool)
        return tracks
