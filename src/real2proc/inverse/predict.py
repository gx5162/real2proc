"""Stage C inference: object crops -> Infinigen generator params with a trained C1 model.

    model = InverseModel("logs/c1_small/last.pt")
    pred = model.predict(crops, "cabinet")   # crops: RGBA uint8 [H, W, 4], alpha = mask
    pred.params                              # valid params for build_asset("cabinet", ...)

The model is single-view: it samples ``num_samples`` param vectors per crop. Of all
samples (every crop), the one closest to the others in encoded space (the medoid) is
the prediction, so a single bad crop or sample cannot decide; every sample is kept for
refinement (C2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from real2proc.inverse.dino import DEFAULT_CHECKPOINT as DINO_CHECKPOINT


def sample(model, diffusion, y, generator_id: int, dim: int, seed: int | None = None):
    """Sample encoded param vectors, one per row of DINOv2 tokens ``y`` [B, 256, 768]
    -> float32 numpy [B, dim]."""
    import torch

    if seed is None:
        return _sample(model, diffusion, y, generator_id, dim)
    # every denoising step draws noise from torch's global RNG: seed all of it, and
    # leave the caller's RNG state as it was
    devices = [y.device] if y.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        return _sample(model, diffusion, y, generator_id, dim)


def _sample(model, diffusion, y, generator_id, dim):
    import torch

    noise = torch.randn(len(y), 1, dim, device=y.device)
    g = torch.full((len(y),), generator_id, device=y.device)
    out = diffusion.p_sample_loop(
        model,
        noise.shape,
        noise,
        clip_denoised=True,
        model_kwargs={"y": y, "generator": g},
        device=y.device,
    )
    return out[:, 0].float().cpu().numpy()


def medoid(samples: np.ndarray) -> int:
    """Index of the row with the smallest mean distance to the other rows."""
    d = np.linalg.norm(samples[:, None] - samples[None], axis=-1)
    return int(d.mean(axis=1).argmin())


@dataclass
class Prediction:
    generator: str
    params: dict
    x: np.ndarray  # [dim] the chosen encoded vector
    view: int  # index of the crop the chosen sample came from
    samples: np.ndarray  # [num_crops * num_samples, dim], crop-major
    spread: float  # mean distance of the samples to the chosen one (encoded space)


class InverseModel:
    """A trained C1 checkpoint from scripts/train_inverse.py (EMA weights)."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cuda",
        sampling_steps: int = 100,
        dino_checkpoint: str | Path = DINO_CHECKPOINT,
    ):
        import torch

        from real2proc.inverse.dino import Dino
        from real2proc.inverse.dipcg.diffusion import create_diffusion
        from real2proc.inverse.dipcg.models import DiT_models
        from real2proc.inverse.encoding import ParamEncoding
        from real2proc.procgen.schema import SCHEMAS

        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"no inverse model checkpoint at {checkpoint} (train one with "
                "scripts/train_inverse.py)"
            )
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if "generators" not in ckpt:
            raise ValueError(
                f"{checkpoint} has no generator list (written by an older "
                "train_inverse.py); retrain"
            )
        self.checkpoint = str(checkpoint)
        self.generators = {g["name"]: g for g in ckpt["generators"]}
        self.trained = list(ckpt["trained"])
        for name in self.trained:
            current = ParamEncoding(SCHEMAS[name]).fingerprint
            if self.generators[name]["encoding"] != current:
                raise ValueError(
                    f"{checkpoint}: {name} was trained with encoding "
                    f"{self.generators[name]['encoding']}, current schema encodes as "
                    f"{current}; retrain"
                )
        self.encodings = {n: ParamEncoding(SCHEMAS[n]) for n in self.trained}
        self.device = device
        model = DiT_models[ckpt["args"]["model"]](
            condition_channels=768, generator_dims=ckpt["generator_dims"]
        )
        model.load_state_dict(ckpt["ema"])
        self.model = model.to(device).eval()
        self.diffusion = create_diffusion(timestep_respacing=str(sampling_steps))
        self.dino = Dino(device, dino_checkpoint)

    def covers(self, generator: str) -> bool:
        return generator in self.trained

    def predict(
        self, crops: list[np.ndarray], generator: str, num_samples: int = 8, seed: int = 0
    ) -> Prediction:
        """crops: RGBA uint8 [H, W, 4] views of one object (alpha = mask)."""
        import torch

        from real2proc.inverse.data.objects import to_dino_input

        if not self.covers(generator):
            raise ValueError(f"model was not trained on {generator!r}; it covers {self.trained}")
        if not crops:
            raise ValueError("no crops")
        images = torch.from_numpy(np.stack([to_dino_input(c) for c in crops])).to(self.device)
        with torch.no_grad():
            y = self.dino(images).repeat_interleave(num_samples, dim=0)
            g = self.generators[generator]
            samples = sample(self.model, self.diffusion, y, g["id"], g["dim"], seed)
        best = medoid(samples)
        x = samples[best]
        return Prediction(
            generator=generator,
            params=self.encodings[generator].decode(x),
            x=x,
            view=best // num_samples,
            samples=samples,
            spread=float(np.linalg.norm(samples - x, axis=1).mean()),
        )
