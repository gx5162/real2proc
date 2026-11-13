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

Each copied file starts with a two-line header naming its upstream path; everything
below that header is the upstream file unchanged. Keep it that way: put
real2proc-specific code outside this folder, and mark any edit made here.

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

## Dependencies (not yet in `envs/real2proc.yml`)

`torch`, `torchvision`, `timm`, `xformers` (memory-efficient attention in
`models.py`), `Pillow`; `utils/dinov2.py` loads DINOv2 via `torch.hub`.
