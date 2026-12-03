"""Train the shared C1 diffusion model (DI-PCG DiT, one model for several generators) on
DI-PCG-layout data from scripts/gen_data.py.

    python scripts/train_inverse.py data/synth/objects --generators box cabinet door \
        --steps 3000 --out logs/c1_small

Frozen DINOv2 ViT-B/14 patch tokens condition the DiT (computed on the fly, not
cached). Batches hold one generator each. Every --eval-every steps (and at the end) the
EMA model samples params for a few views per generator and reports the masked mean
absolute error to the ground-truth encoding, next to a baseline (another object's
encoding of the same generator); with test data, on the test split.
"""

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from real2proc.inverse.data.objects import (
    GeneratorBatchSampler,
    ObjectViewsDataset,
    load_generators,
)
from real2proc.inverse.dino import DEFAULT_CHECKPOINT as DINO_CHECKPOINT
from real2proc.inverse.dino import load_dinov2
from real2proc.inverse.dipcg.diffusion import create_diffusion
from real2proc.inverse.dipcg.models import DiT_models
from real2proc.inverse.dipcg.utils.train_utils import requires_grad, update_ema


class Dino:
    """Frozen DINOv2 ViT-B/14; [B, 3, 224, 224] -> patch tokens [B, 256, 768]."""

    def __init__(self, device, checkpoint=DINO_CHECKPOINT):
        self.model = load_dinov2("dinov2_vitb14", checkpoint).to(device)
        requires_grad(self.model, False)

    @torch.no_grad()
    def __call__(self, images):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model.get_intermediate_layers(images)[0].float()


def _mae(a, b, mask):
    return float((np.abs(a - b) * mask).sum() / mask.sum())


@torch.no_grad()
def evaluate(model, diffusion, dino, ds, device, per_generator=8, seed=0):
    """Masked MAE of sampled params vs ground truth, per generator; baseline = MAE of
    another object's ground truth (what a model ignoring the image would score)."""
    from real2proc.inverse.encoding import ParamEncoding
    from real2proc.procgen.schema import SCHEMAS

    rng = np.random.default_rng(seed)
    out = {}
    for name in ds.generators:
        gid = ds.index[name]["id"]
        idx_all = np.flatnonzero(ds.generator_ids == gid)
        idx = rng.choice(idx_all, min(per_generator, len(idx_all)), replace=False)
        items = [ds[int(i)] for i in idx]
        images = torch.from_numpy(np.stack([it["image"] for it in items])).to(device)
        x = np.stack([it["x"] for it in items])
        m = np.stack([it["x_mask"] for it in items])
        y = dino(images)
        g = torch.full((len(items),), gid, device=device)
        noise = torch.randn(len(items), 1, x.shape[1], device=device)
        kwargs = {"y": y, "generator": g}
        pred = (
            diffusion.p_sample_loop(
                model, noise.shape, noise, clip_denoised=True, model_kwargs=kwargs, device=device
            )[:, 0]
            .cpu()
            .numpy()
        )
        others = np.stack([ds[int(j)]["x"] for j in rng.choice(idx_all, len(items))])
        enc = ParamEncoding(SCHEMAS[name])
        for p in pred:  # every sampled vector decodes to valid params
            SCHEMAS[name].validate(enc.decode(p))
        out[name] = {"mae": _mae(pred, x, m), "baseline_mae": _mae(others, x, m)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("data", help="dataset root (generators.json, <generator>/...)")
    ap.add_argument("--generators", nargs="+", default=None, help="default: all with data")
    ap.add_argument("--out", default="logs/c1")
    ap.add_argument("--model", default="DiT_mini", choices=sorted(DiT_models))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument(
        "--ema-decay", type=float, default=0.9999, help="DI-PCG: 0.9999; lower for short runs"
    )
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--sampling-steps", default="100", help="respaced steps for evaluation")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--dino-checkpoint", default=str(DINO_CHECKPOINT), help="DINOv2 ViT-B/14 weights"
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = ObjectViewsDataset(args.data, "train", args.generators)
    has_test = all(train.index[n].get("test", 0) > 0 for n in train.generators)
    evalset = ObjectViewsDataset(args.data, "test", train.generators) if has_test else train
    dims = [g["dim"] for g in load_generators(args.data)]
    print(
        f"train: {len(train)} views of {train.generators}; eval on "
        f"{'test' if has_test else 'train (no test data)'}",
        flush=True,
    )

    model = DiT_models[args.model](condition_channels=768, generator_dims=dims).to(device)
    ema = deepcopy(model).to(device)
    requires_grad(ema, False)
    update_ema(ema, model, decay=0)
    ema.eval()
    diffusion = create_diffusion(timestep_respacing="")
    sampler = create_diffusion(timestep_respacing=args.sampling_steps)
    dino = Dino(device, args.dino_checkpoint)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0)
    print(f"DiT params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    loader = DataLoader(
        train,
        batch_sampler=GeneratorBatchSampler(train.generator_ids, args.batch_size, seed=args.seed),
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
    )
    log = open(out / "log.jsonl", "a")  # noqa: SIM115 -- open for the whole run
    step, t0, losses = 0, time.time(), []
    while step < args.steps:
        for batch in loader:
            x = batch["x"].to(device)[:, None]  # [B, 1, D]
            m = batch["x_mask"].to(device)[:, None]
            g = batch["generator"].to(device)
            y = dino(batch["image"].to(device))
            t = torch.randint(0, diffusion.num_timesteps, (x.shape[0],), device=device)
            loss = diffusion.training_losses(model, x, t, {"y": y, "generator": g}, loss_mask=m)[
                "loss"
            ].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            update_ema(ema, model, decay=args.ema_decay)
            losses.append(loss.item())
            step += 1
            if step % 100 == 0:
                rec = {"step": step, "loss": float(np.mean(losses)), "s": round(time.time() - t0)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                losses = []
            if step % args.eval_every == 0 or step == args.steps:
                res = evaluate(ema, sampler, dino, evalset, device, seed=args.seed)
                rec = {"step": step, "eval": res}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
            if step >= args.steps:
                break
    ckpt = {"model": model.state_dict(), "ema": ema.state_dict(), "args": vars(args),
            "generator_dims": dims}  # fmt: skip
    torch.save(ckpt, out / "last.pt")
    print(f"saved {out / 'last.pt'}", flush=True)


if __name__ == "__main__":
    main()
