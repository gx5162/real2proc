# Third-party code: DI-PCG

The files in this folder are copied from DI-PCG (Zhao et al., "DI-PCG: Diffusion-based
Efficient Inverse Procedural Content Generation for High-quality 3D Asset Creation",
CVPR 2025):

- Repository: https://github.com/TencentARC/DI-PCG
- Commit: `d2645b139f790c41a30d00d3e521d62aaa1e1e46` (2025-03-23)
- Copyright (C) 2024 THL A29 Limited, a Tencent company. All rights reserved.

| here | upstream |
|---|---|
| `models.py` | `core/models.py` (DiT denoiser; derived from facebookresearch/DiT) |
| `diffusion/*.py` | `core/diffusion/*.py` (Gaussian diffusion; from OpenAI GLIDE / ADM / IDDPM via DiT) |
| `utils/dinov2.py` | `core/utils/dinov2.py` (DINOv2 image features) |
| `utils/train_utils.py` | `core/utils/train_utils.py` (EMA, logging, checkpoint loading) |

Each copied file starts with a two-line header naming its upstream path; below it,
the upstream file is unchanged except for the edits listed here, each marked
`# real2proc` in the code. Put other real2proc-specific code outside this folder.

## real2proc modifications

- `models.py`
  - `MultiHeadCrossAttention`: `torch.nn.functional.scaled_dot_product_attention`
    on batched `[B, M, C]` conditions instead of xformers' block-diagonal attention
    over a flattened batch (same result; drops the xformers dependency).
  - `DiT(generator_dims=...)`: one model for several generators. `input_size` becomes
    the longest generator; the fixed sin-cos `pos_embed` is sliced to the batch's
    length `T`; new learned `generator_embed` (added to the timestep conditioning) and
    `slot_embed` (one row per (generator, slot), offset by `slot_offsets`).
    `forward(x, t, y, generator=None)`; each batch holds one generator.
    `generator_dims=None` keeps the original single-generator model.
  - `DiT.forward`: the condition stays `[B, M, C]` (no `y_lens`), and the block
    checkpointing passes `use_reentrant=False`.
- `diffusion/gaussian_diffusion.py`: `mean_flat(tensor, mask=None)`, and a `loss_mask`
  argument to `training_losses` / `_vb_terms_bpd`, so the MSE and VB terms average only
  over slots where the encoding's `x_mask` is 1 (padding / unreached params are 0).
- `utils/dinov2.py`: `Dinov2Model` loads DINOv2 through `real2proc.inverse.dino`
  (pinned local code + local weights, no network) instead of `torch.hub` from GitHub.

## License

`LICENSE-DI-PCG.txt` is DI-PCG's `License.txt`, unchanged. In short:

- **DI-PCG code and weights:** "License Terms of the DI-PCG", an MIT-style grant limited
  to academic, research and education use; no commercial or production use. The
  copyright and permission notice must be kept in all copies or substantial portions.
- **DiT** (Meta), which `models.py` and `diffusion/` derive from: CC BY-NC 4.0
  (attribution, non-commercial; adaptations must stay non-commercial).
- **DINOv2** (Meta): Apache 2.0. **Infinigen** (Princeton): BSD 3-Clause.

This folder is therefore research-only and non-commercial regardless of the license
chosen for the rest of real2proc. Acknowledge DI-PCG and DiT in publications that use it.

Not copied: data preparation (`scripts/prepare_data.py`, `core/dataset.py`,
`core/assets/`, which use DI-PCG's own Infinigen generators), the training and sampling
scripts (`scripts/train_diffusion.py`, `scripts/sample_diffusion.py`), and the demo.
real2proc provides its own data pipeline (`procgen`, `synth/objects`).

## Dependencies

`torch`, `torchvision`, `timm`, `tqdm`, `Pillow` (pyproject extra `ml`; install torch
from the CUDA 12.8 index first, see README). `utils/dinov2.py` and
`scripts/train_inverse.py` load DINOv2 offline through `real2proc.inverse.dino`
(code from the `third_party/dinov2` submodule, weights from `data/checkpoints/dinov2/`).
