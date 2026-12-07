"""SAM 3 video wrapper (Hugging Face ``transformers``): frames + text prompts -> Tracks.

Needs ``transformers`` with SAM 3 (>= 5.x; see pyproject's ``instances`` extra) and
access to the gated ``facebook/sam3`` checkpoint (README, "Model checkpoints").
Written against transformers 5.25.1.

Every prompt is detected and tracked in one pass. Each SAM 3 object belongs to the
prompt that found it; objects of different prompts may overlap (the same cabinet found
as "cabinet" and "cupboard"), which ``aggregate`` merges.

Memory: the session keeps every frame's outputs for every object (it is built for
interactive use: clicks on any past frame, tracking backwards), ~3.4 MB per object
per frame, never freed: a 6000-object-frame video fills a 16 GB GPU. Tracking only
looks back a few frames, so ``prune_session`` drops the rest after every frame, which
keeps the stored outputs bounded by the number of objects alone.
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
        tracker_cfg = self.model.config.tracker_config
        recent = tracker_cfg.num_maskmem + 1  # non-conditioning frames whose memory is kept
        cond = tracker_cfg.max_cond_frame_num  # conditioning frames kept per object

        tracks = Tracks(frame_ids=frame_ids, source_size=(h, w))
        with torch.inference_mode():
            for out in self.model.propagate_in_video_iterator(
                inference_session=session, show_progress_bar=progress
            ):
                prune_session(session, recent, cond)
                check_free_ram()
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


# what a stored frame output holds that tracking may read again: the mask memory (read
# for the last num_maskmem - 1 frames and the max_cond_frame_num closest conditioning
# frames), pred_masks (re-read only for the frame being processed). high_res_masks is
# the memory encoder's input, used on its own frame only. The object pointer and score
# (a few KB) are never dropped: pointers are read from the last 16 frames.
HEAVY_KEYS = ("maskmem_features", "maskmem_pos_enc", "pred_masks")


def prune_session(session, recent: int, cond: int) -> int:
    """Drop stored SAM 3 outputs that forward tracking never reads again; returns how
    many tensors were dropped.

    Per object: ``high_res_masks`` of every frame but the newest; the heavy outputs of
    non-conditioning frames older than the newest ``recent``, and of conditioning frames
    (where a detection re-anchored the object) but the newest ``cond``. Tracking reads
    the mask memory of the last ``num_maskmem - 1`` frames and of the ``cond`` closest
    conditioning frames (``Sam3TrackerVideoModel._gather_memory_frame_outputs``); going
    forward, the closest are the newest. Entries stay (with pointer and score) so the
    session's bookkeeping is untouched; a dropped tensor read again would be a KeyError,
    not a silent change. Only for one forward pass: not for clicks on past frames or
    tracking backwards.
    """
    dropped = 0
    for per_obj in session.output_dict_per_obj.values():
        newest = max((f for outs in per_obj.values() for f in outs), default=None)
        for storage, outs in per_obj.items():
            frames = sorted(outs)
            keep = frames[-(cond if storage == "cond_frame_outputs" else recent) :]
            for f in frames:
                out = outs[f]
                old = [k for k in HEAVY_KEYS if k in out] if f not in keep else []
                if f != newest and "high_res_masks" in out:
                    old.append("high_res_masks")
                for k in old:
                    del out[k]
                dropped += len(old)
                if f in keep and f != newest:
                    _own_storage(out)
    return dropped


def _own_storage(out: dict):
    """Copy kept tensors that are slices of a bigger one: the mask memory of a frame is
    stored as one slice per object of a tensor over all objects, and one kept slice
    would keep the whole tensor alive."""
    for k in HEAVY_KEYS:
        v = out.get(k)
        if v is not None and v.untyped_storage().nbytes() > v.numel() * v.element_size():
            out[k] = v.clone()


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
