"""The models of the architecture ablation: what predicts a generator's params best
from one image, the DI-PCG diffusion model or a plain regression?

    net = build("vit", generator_dims)                     # ViT encoder + MLP head
    net = build("cnn", generator_dims)                     # CNN encoder + MLP head
    net = build("vit", generator_dims, head="diffusion")   # DI-PCG: frozen ViT + DiT
    loss = net.loss(images, generator, x, x_mask)          # [B, 3, 224, 224], [B], [B, D]
    pred = net(images, generator)                          # [B, D], diffusion [B, K, D]

All three follow the conventions of the DI-PCG pipeline: one shared model for every
generator, images on a white background with the DINOv2 (= ImageNet) normalization,
targets the encoded params in [-1, 1], a batch holds one generator, and slots that are
absent or that no image shows (``ParamEncoding.predicted``) are left out of the loss.

``RegressionNet`` (head "mlp"): an image encoder, an MLP, and one output layer per
generator, trained with a mean squared error. Encoders (``ENCODERS``): "vit" DINOv2
ViT-B/14 (class token + mean patch token), "cnn" torchvision's ResNet-50 (pooled
features), both from local pretrained checkpoints; "tiny" is a two-layer conv net for
tests.

``DiffusionNet`` (head "diffusion"): the DI-PCG model of scripts/train_inverse.py. The
frozen DINOv2 ViT-B/14 patch tokens of the image condition a DiT that denoises the
param vector; an averaged copy of the DiT (EMA) makes the predictions, K samples per
image.

``evaluate_models`` scores either with the per-slot skill of evaluate.py.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from real2proc.inverse.dino import DEFAULT_CHECKPOINT as DINO_CHECKPOINT
from real2proc.inverse.dino import DINOV2_REPO, REPO_ROOT, load_dinov2

ENCODERS = ("vit", "cnn", "tiny")
HEADS = ("mlp", "diffusion")
# torchvision's ResNet-50, IMAGENET1K_V2 weights (README, "Model checkpoints")
CNN_CHECKPOINT = REPO_ROOT / "data" / "checkpoints" / "resnet50" / "resnet50-11ad3fa6.pth"


class VitEncoder(nn.Module):
    """DINOv2 ViT-B/14: [B, 3, 224, 224] -> [B, 1536] (class token, mean patch token)."""

    dim = 1536

    def __init__(self, checkpoint: str | Path = DINO_CHECKPOINT, pretrained: bool = True):
        super().__init__()
        if pretrained:
            self.model = load_dinov2("dinov2_vitb14", checkpoint)
        else:
            self.model = torch.hub.load(str(DINOV2_REPO), "dinov2_vitb14", source="local",
                                        pretrained=False, verbose=False)  # fmt: skip

    def forward(self, images):
        f = self.model.forward_features(images)
        return torch.cat([f["x_norm_clstoken"], f["x_norm_patchtokens"].mean(1)], -1)


class CnnEncoder(nn.Module):
    """ResNet-50: [B, 3, 224, 224] -> [B, 2048] (the pooled features before its fc).
    Its batch norms keep the pretrained statistics: a training batch holds one
    generator, so its own statistics are not those of the data."""

    dim = 2048

    def __init__(self, checkpoint: str | Path = CNN_CHECKPOINT, pretrained: bool = True):
        super().__init__()
        from torchvision.models import resnet50

        self.model = resnet50(weights=None)
        if pretrained:
            if not Path(checkpoint).is_file():
                raise FileNotFoundError(
                    f"ResNet-50 checkpoint not found: {checkpoint} (see README, 'Model checkpoints')"
                )
            self.model.load_state_dict(
                torch.load(checkpoint, map_location="cpu", weights_only=True)
            )
        self.model.fc = nn.Identity()

    def train(self, mode: bool = True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, images):
        return self.model(images)


class TinyEncoder(nn.Module):
    """A small conv net trained from scratch (tests and CPU smoke runs)."""

    dim = 32

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3, 16, 7, stride=4), nn.GELU(), nn.Conv2d(16, 32, 3, stride=4), nn.GELU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )  # fmt: skip

    def forward(self, images):
        return self.model(images)


class VitTokens(VitEncoder):
    """DINOv2 ViT-B/14: [B, 3, 224, 224] -> its patch tokens [B, 256, 768]."""

    dim = 768

    def forward(self, images):
        return self.model.get_intermediate_layers(images)[0]


class TinyTokens(TinyEncoder):
    """``TinyEncoder`` before its pooling: [B, 3, 224, 224] -> [B, 196, 32]."""

    def forward(self, images):
        return self.model[:4](images).flatten(2).transpose(1, 2)


def _autocast(t: torch.Tensor):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=t.device.type == "cuda")


class RegressionNet(nn.Module):
    """encoder -> MLP (``layers`` hidden layers of ``hidden`` units, the generator's
    embedding added after the first) -> the generator's output layer. With
    ``freeze_encoder`` the encoder is a fixed feature extractor."""

    def __init__(self, encoder: nn.Module, feature_dim: int, generator_dims: list[int],
                 hidden: int = 1024, layers: int = 3, freeze_encoder: bool = False):  # fmt: skip
        super().__init__()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
        self.inp = nn.Linear(feature_dim, hidden)
        self.generator_embed = nn.Embedding(len(generator_dims), hidden)
        self.trunk = nn.Sequential(
            *[m for _ in range(layers - 1) for m in (nn.GELU(), nn.Linear(hidden, hidden))],
            nn.GELU(),
        )
        self.heads = nn.ModuleList(nn.Linear(hidden, d) for d in generator_dims)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_encoder:  # no dropout / batch-norm updates in a frozen encoder
            self.encoder.eval()
        return self

    def forward(self, images, generator):
        """images [B, 3, 224, 224], generator [B] (one id for the whole batch) ->
        [B, D] with D that generator's dim."""
        g = int(generator[0])
        if not bool((generator == g).all()):
            raise ValueError("a batch must hold one generator")
        with torch.set_grad_enabled(not self.freeze_encoder and torch.is_grad_enabled()):
            f = self.encoder(images)
        h = self.inp(f.float()) + self.generator_embed(generator)
        return self.heads[g](self.trunk(h))

    def loss(self, images, generator, x, mask):
        """Mean squared error to the encoded params ``x`` [B, D] where ``mask`` is 1."""
        with _autocast(images):
            pred = self(images, generator)
        return masked_mse(pred.float(), x, mask)

    def after_step(self, step: int) -> None:
        pass

    def head_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]


class DiffusionNet(nn.Module):
    """Frozen token encoder -> DiT (``model``: a key of ``DiT_models``). ``predict_xstart``:
    the DiT predicts the clean vector instead of the noise (DI-PCG predicts the noise,
    which did not learn on this data). ``samples`` vectors are drawn per image with
    ``sampling_steps`` denoising steps, from the EMA copy of the DiT."""

    freeze_encoder = True

    def __init__(self, encoder: nn.Module, feature_dim: int, generator_dims: list[int],
                 model: str = "DiT_mini", predict_xstart: bool = True, ema_decay: float = 0.9999,
                 sampling_steps: int | str = 100, samples: int = 4):  # fmt: skip
        super().__init__()
        from real2proc.inverse.dipcg.diffusion import create_diffusion
        from real2proc.inverse.dipcg.models import DiT_models

        self.encoder = encoder
        self.dit = DiT_models[model](condition_channels=feature_dim, generator_dims=generator_dims)
        self.ema = deepcopy(self.dit)
        for p in [*self.encoder.parameters(), *self.ema.parameters()]:
            p.requires_grad_(False)
        self.generator_dims = list(generator_dims)
        self.ema_decay, self.samples = ema_decay, samples
        self.diffusion = create_diffusion("", predict_xstart=predict_xstart)
        self.sampler = create_diffusion(str(sampling_steps), predict_xstart=predict_xstart)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()
        self.ema.eval()
        return self

    @torch.no_grad()
    def tokens(self, images):
        with _autocast(images):
            return self.encoder(images).float()

    def loss(self, images, generator, x, mask):
        """The diffusion loss at one random timestep per row, where ``mask`` is 1."""
        t = torch.randint(0, self.diffusion.num_timesteps, (len(x),), device=x.device)
        kwargs = {"y": self.tokens(images), "generator": generator}
        losses = self.diffusion.training_losses(self.dit, x[:, None], t, kwargs,
                                                loss_mask=mask[:, None])  # fmt: skip
        return losses["loss"].mean()

    def after_step(self, step: int) -> None:
        """Move the EMA towards the DiT; ``step`` (from 0) shortens its memory early on."""
        from real2proc.inverse.dipcg.utils.train_utils import update_ema

        update_ema(self.ema, self.dit, decay=min(self.ema_decay, (1 + step) / (10 + step)))

    @torch.no_grad()
    def forward(self, images, generator):
        """images [B, 3, 224, 224], generator [B] (one id) -> samples [B, K, D]."""
        g, K = int(generator[0]), self.samples
        if not bool((generator == g).all()):
            raise ValueError("a batch must hold one generator")
        y = self.tokens(images).repeat_interleave(K, dim=0)
        noise = torch.randn(len(y), 1, self.generator_dims[g], device=y.device)
        kwargs = {"y": y, "generator": generator.repeat_interleave(K)}
        out = self.sampler.p_sample_loop(self.ema, noise.shape, noise, clip_denoised=True,
                                         model_kwargs=kwargs, device=y.device)  # fmt: skip
        return out[:, 0].float().unflatten(0, (len(images), K))

    def head_parameters(self):
        return [p for p in self.dit.parameters() if p.requires_grad]


def build(encoder: str, generator_dims: list[int], pretrained: bool = True,
          dino_checkpoint: str | Path = DINO_CHECKPOINT, cnn_checkpoint: str | Path = CNN_CHECKPOINT,
          head: str = "mlp", **kw) -> RegressionNet | DiffusionNet:  # fmt: skip
    """The model with one of ``ENCODERS`` and one of ``HEADS``; ``kw`` goes to its class.
    The diffusion head reads patch tokens, so it takes the "vit" (or "tiny") encoder."""
    if head == "diffusion":
        if encoder not in ("vit", "tiny"):
            raise ValueError(f"the diffusion head needs the vit encoder, not {encoder!r}")
        enc = VitTokens(dino_checkpoint, pretrained) if encoder == "vit" else TinyTokens()
        return DiffusionNet(enc, enc.dim, generator_dims, **kw)
    if head != "mlp":
        raise ValueError(f"unknown head {head!r} (one of {HEADS})")
    if encoder == "vit":
        enc = VitEncoder(dino_checkpoint, pretrained)
    elif encoder == "cnn":
        enc = CnnEncoder(cnn_checkpoint, pretrained)
    elif encoder == "tiny":
        enc = TinyEncoder()
    else:
        raise ValueError(f"unknown encoder {encoder!r} (one of {ENCODERS})")
    return RegressionNet(enc, enc.dim, generator_dims, **kw)


def masked_mse(pred: torch.Tensor, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over the slots where ``mask`` is 1."""
    return ((pred - x) ** 2 * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def predict(net, images: np.ndarray, generator: int, device: str, batch_size: int = 64,
            seed: int | None = 0) -> np.ndarray:  # fmt: skip
    """images [N, 3, 224, 224] of one generator -> encoded params in [-1, 1], [N, K, D]
    (K samples per image; K = 1 for a regression). The samples follow ``seed``, and the
    caller's random state is left as it was."""
    out = []
    devices = [torch.device(device)] if str(device).startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
        if seed is not None:
            torch.manual_seed(seed)
        for k in range(0, len(images), batch_size):
            im = torch.from_numpy(images[k : k + batch_size]).to(device)
            g = torch.full((len(im),), generator, dtype=torch.long, device=device)
            with _autocast(im):
                p = net(im, g)
            p = p[:, None] if p.ndim == 2 else p
            out.append(p.float().clamp(-1, 1).cpu().numpy())
    return np.concatenate(out)


def evaluate_models(net, ds, prior_ds, device: str, max_views: int = 480,
                    seed: int = 0) -> dict:  # fmt: skip
    """Per generator of ``ds`` (an ``ObjectViewsDataset``): the slot rows and summary of
    evaluate.py, and the whole-vector MAE with its baseline (another object's vector),
    over up to ``max_views`` of its views (the same ones for a given seed). A model that
    samples is scored on the mean of its samples. The guess that ignores the image comes
    from ``prior_ds``'s objects (the training set)."""
    from real2proc.inverse.encoding import ParamEncoding
    from real2proc.inverse.evaluate import slot_skill, summarize
    from real2proc.procgen.schema import SCHEMAS

    was_training = net.training
    net.eval()
    rng = np.random.default_rng(seed)
    out = {}
    for name in ds.generators:
        enc = ParamEncoding(SCHEMAS[name])
        gid = ds.index[name]["id"]
        idx = np.flatnonzero(ds.generator_ids == gid)
        if len(idx) == 0 or name not in prior_ds.generators:
            continue
        idx = np.sort(rng.choice(idx, min(max_views, len(idx)), replace=False))
        items = [ds[int(i)] for i in idx]
        x = np.stack([it["x"] for it in items])
        mask = np.stack([it["x_mask"] for it in items]) * enc.predicted
        pred = predict(net, np.stack([it["image"] for it in items]), gid, device, seed=seed)
        prior_x, prior_mask = prior_ds.object_labels(name)
        prior_mask = prior_mask * enc.predicted
        rows = slot_skill(enc, pred, x, mask, prior_x, prior_mask)
        den = max(float(mask.sum()), 1e-6)
        other = prior_x[rng.integers(len(prior_x), size=len(x))]
        out[name] = {
            **summarize(rows),
            "views": len(idx),
            "mae": float((np.abs(pred.mean(1) - x) * mask).sum() / den),
            "baseline_mae": float((np.abs(other - x) * mask).sum() / den),
            "rows": rows,
        }
    net.train(was_training)
    return out


def format_table(results: dict) -> str:
    """One line per generator, then the totals."""
    head = f"{'generator':16s} {'slots':>5s} {'skill':>6s} {'>0.3':>5s} {'<0.05':>6s} {'MAE':>6s} {'base':>6s}"
    lines = [head]
    for name, r in results.items():
        lines.append(f"{name:16s} {r['slots']:5d} {r['skill']:6.2f} {r['skill_gt_0.3']:5d} "
                     f"{r['skill_lt_0.05']:6d} {r['mae']:6.3f} {r['baseline_mae']:6.3f}")  # fmt: skip
    if results:
        n = len(results)
        lines.append(
            f"{'all':16s} {sum(r['slots'] for r in results.values()):5d} "
            f"{sum(r['skill'] for r in results.values()) / n:6.2f} "
            f"{sum(r['skill_gt_0.3'] for r in results.values()):5d} "
            f"{sum(r['skill_lt_0.05'] for r in results.values()):6d} "
            f"{sum(r['mae'] for r in results.values()) / n:6.3f} "
            f"{sum(r['baseline_mae'] for r in results.values()) / n:6.3f}"
        )
    return "\n".join(lines)
