"""Frozen DINOv2 image encoder, loaded offline.

Code comes from the pinned submodule third_party/dinov2 and weights from
data/checkpoints/dinov2/ (README, "Model checkpoints"), so nothing is fetched at run
time and every machine runs the same code. Same model and weights as
``torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")``.
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DINOV2_REPO = REPO_ROOT / "third_party" / "dinov2"
DEFAULT_CHECKPOINT = REPO_ROOT / "data" / "checkpoints" / "dinov2" / "dinov2_vitb14_pretrain.pth"


def load_dinov2(
    arch: str = "dinov2_vitb14",
    checkpoint: str | Path = DEFAULT_CHECKPOINT,
    repo: str | Path = DINOV2_REPO,
):
    """DINOv2 backbone in eval mode on the CPU, from local code and weights."""
    import torch

    repo, checkpoint = Path(repo), Path(checkpoint)
    if not (repo / "hubconf.py").is_file():
        raise FileNotFoundError(f"no DINOv2 code at {repo}; run `git submodule update --init`")
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"DINOv2 checkpoint not found: {checkpoint} (see README, 'Model checkpoints')"
        )
    model = torch.hub.load(str(repo), arch, source="local", pretrained=False, verbose=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.eval()


class Dino:
    """Frozen DINOv2 ViT-B/14: [B, 3, 224, 224] -> patch tokens [B, 256, 768]."""

    def __init__(self, device: str, checkpoint: str | Path = DEFAULT_CHECKPOINT):
        self.device = device
        self.model = load_dinov2("dinov2_vitb14", checkpoint).to(device)
        for p in self.model.parameters():
            p.requires_grad_(False)

    def __call__(self, images):
        import torch

        with (
            torch.no_grad(),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")),
        ):
            return self.model.get_intermediate_layers(images)[0].float()
