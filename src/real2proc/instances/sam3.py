"""SAM 3 image wrapper (Hugging Face ``transformers``): keyframes + text prompts -> Tracks.

Needs ``transformers`` with SAM 3 (>= 5.x; see pyproject's ``instances`` extra) and
access to the gated ``facebook/sam3`` checkpoint (README, "Model checkpoints").
Written against transformers 5.25.1.

Every prompt is detected in every keyframe on its own (no tracking); each detection
belongs to the prompt that found it. Detections of different prompts may overlap (the
same cabinet found as "cabinet" and "cupboard"); which are one object is decided in 3D
(``instances.lift``).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from real2proc.instances.aggregate import Detection, Tracks

DEFAULT_MODEL = "data/checkpoints/sam3"


class Sam3Detector:
    """SAM 3 on single images (no tracking): every prompt on every frame on its own.

    Each detection is its own "track" in the returned ``Tracks`` (one mask, one frame):
    which detections are one object is decided later in 3D (``instances.lift``). Memory
    is that of one image: the image is encoded once and every prompt reuses it."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "cuda", gpu_fraction: float = 0.6):
        """model: a local folder (``hf download facebook/sam3 --local-dir ...``) or a
        Hugging Face id. gpu_fraction: the most of the GPU this process may hold (the
        GPU may also drive the display); at the cap, PyTorch frees its cache instead."""
        import os

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        import torch
        from transformers import Sam3Model, Sam3Processor

        path = Path(model)
        local = path.is_absolute() or path.parts[0] in ("data", ".", "..")
        if local and not (path / "config.json").is_file():
            raise FileNotFoundError(
                f"no SAM 3 checkpoint in {model} (see README, 'Model checkpoints')"
            )
        self.device = device
        if device.startswith("cuda") and gpu_fraction < 1:
            index = torch.device(device).index
            torch.cuda.set_per_process_memory_fraction(
                gpu_fraction, torch.cuda.current_device() if index is None else index
            )
        self.dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        # the video checkpoint holds the detector too (Sam3Model reads its detector_config)
        self.model = Sam3Model.from_pretrained(model).to(device, dtype=self.dtype).eval()
        self.processor = Sam3Processor.from_pretrained(model)

    def detect(
        self,
        frames: list[np.ndarray],
        frame_ids,
        prompts: list[str],
        min_score: float = 0.4,
        progress: bool = True,
    ) -> Tracks:
        """Detect every prompt in every frame (RGB uint8); full-resolution masks.
        Detections below ``min_score`` are dropped."""
        import torch

        frame_ids = [int(i) for i in frame_ids]
        if len(frame_ids) != len(frames):
            raise ValueError("frames and frame_ids differ in length")
        h, w = frames[0].shape[:2]
        tracks = Tracks(frame_ids=frame_ids, source_size=(h, w))
        with torch.inference_mode():
            text = self.processor(text=prompts, return_tensors="pt").to(self.device)
            text_embeds = self.model.get_text_features(
                input_ids=text["input_ids"], attention_mask=text["attention_mask"]
            )
            for n, (fid, frame) in enumerate(zip(frame_ids, frames)):
                check_free_ram()
                img = self.processor(images=frame, return_tensors="pt").to(self.device)
                vision = self.model.get_vision_features(
                    pixel_values=img["pixel_values"].to(self.dtype)
                )
                for p, prompt in enumerate(prompts):
                    # the model reads only pooler_output (the projected text tokens)
                    emb = SimpleNamespace(pooler_output=text_embeds.pooler_output[p : p + 1])
                    out = self.model(
                        vision_embeds=vision,
                        text_embeds=emb,
                        attention_mask=text["attention_mask"][p : p + 1],
                    )
                    r = self.processor.post_process_instance_segmentation(
                        out, threshold=min_score, target_sizes=[(h, w)]
                    )[0]
                    scores = r["scores"].float().cpu().numpy()
                    boxes = r["boxes"].float().cpu().numpy()
                    for k in range(len(scores)):
                        m = r["masks"][k].cpu().numpy().astype(bool)
                        area = float(m.mean())
                        if area == 0:
                            continue
                        t = len(tracks.prompt)
                        tracks.prompt[t] = prompt
                        tracks.detections.append(
                            Detection(t, fid, float(scores[k]), area, boxes[k].tolist())
                        )
                        tracks.masks.setdefault(fid, {})[t] = m
                if progress:
                    print(f"  keyframe {n + 1}/{len(frames)}: {len(tracks.prompt)} detections",
                          flush=True)  # fmt: skip
        return tracks


def check_free_ram(min_gb: float = 4.0):
    """Stop before the machine runs out of RAM (and swaps until the desktop freezes)."""
    try:
        with open("/proc/meminfo") as f:
            info = dict(line.split(":", 1) for line in f)
    except OSError:  # not Linux
        return
    free_gb = int(info["MemAvailable"].split()[0]) / 2**20
    if free_gb < min_gb:
        raise MemoryError(f"SAM 3 stopped: only {free_gb:.1f} GB of RAM left")
