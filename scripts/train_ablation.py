"""Architecture ablation: train one of three models that predict the generator params
from one image (inverse/ablation.py), each under the same protocol.

    D=data/synth/objects
    python scripts/train_ablation.py $D --encoder vit --out logs/abl_vit_mlp
    python scripts/train_ablation.py $D --encoder cnn --lr 3e-4 --encoder-lr 1e-4 \\
        --out logs/abl_cnn_mlp
    python scripts/train_ablation.py $D --head diffusion --weight-decay 0 --warmup 500 \\
        --schedule constant --grad-clip 0 --out logs/abl_dipcg

The protocol, the same for every model: the first --objects (300) training objects of
every generator, each with all its views, on a white background at 224x224 with the
DINOv2 (= ImageNet) normalization; --steps 150000 at --batch-size 32, a batch holding
one generator; AdamW; one --seed. For a given seed every model starts from the same
random state and is given the same batches in the same order (also when a run is cut
into several jobs with --hours and --resume), and is scored on the same views. What
differs between models is the architecture and the optimizer settings: the learning
rates, weight decay and schedule (the third line above has DI-PCG's).

Every --eval-every steps and at the end the model is scored on held-out objects
(training objects for generators without any) with the per-param skill of
inverse/evaluate.py; the last table is also written to <out>/eval.json. The held-out
objects are the whole rendered test split (the dataset's "held_out"): the protocol
fixes the steps and settings, so nothing is chosen on them. --eval-only scores a
finished run again, e.g. once held-out objects exist for more generators.

Slurm: scripts/slurm/train_ablation.sh.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from real2proc.inverse.ablation import (
    CNN_CHECKPOINT,
    DINO_CHECKPOINT,
    ENCODERS,
    HEADS,
    build,
    evaluate_models,
    format_table,
)
from real2proc.inverse.data.objects import (
    GeneratorBatchSampler,
    ObjectViewsDataset,
    load_generators,
)
from real2proc.inverse.dipcg.models import DiT_models
from real2proc.inverse.encoding import ParamEncoding
from real2proc.procgen.schema import SCHEMAS


def lr_scale(step: int, warmup: int, steps: int, schedule: str = "cosine") -> float:
    """Linear warm-up over ``warmup`` steps, then constant, or a cosine decay to 0 at
    ``steps``."""
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    if schedule == "constant":
        return 1.0
    return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(steps - warmup, 1))))


def epoch_batches(generator_ids, batch_size: int, seed: int, step: int) -> list[list[int]]:
    """The batches that follow step ``step``, to the end of its epoch. Epoch e's batches
    depend on (seed, e) only, so a run sees the same sequence however it is cut into
    jobs, and so does every model."""
    per_epoch = len(GeneratorBatchSampler(generator_ids, batch_size))
    epoch, skip = divmod(step, per_epoch)
    return list(GeneratorBatchSampler(generator_ids, batch_size, seed=[seed, epoch]))[skip:]


def save(out: Path, net, opt, step: int, args, generators: list[dict], trained: list[str]):
    keep = lambda k: not (net.freeze_encoder and k.startswith("encoder."))
    ckpt = {
        "format": "ablation-1", "step": step, "args": vars(args), "trained": trained,
        "generators": generators, "generator_dims": [g["dim"] for g in generators],
        "model": {k: v for k, v in net.state_dict().items() if keep(k)},
        "opt": opt.state_dict(),
    }  # fmt: skip
    tmp = out / "last.pt.tmp"
    torch.save(ckpt, tmp)
    tmp.replace(out / "last.pt")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", help="dataset root (generators.json, <generator>/...)")
    ap.add_argument("--generators", nargs="+", default=None, help="default: all with data")
    ap.add_argument("--out", default="logs/ablation")
    ap.add_argument("--encoder", default="vit", choices=ENCODERS)
    ap.add_argument("--head", default="mlp", choices=HEADS,
                    help="diffusion: the DI-PCG model, on the frozen vit encoder")  # fmt: skip
    ap.add_argument("--freeze-encoder", action="store_true", help="train the MLP head only")
    ap.add_argument("--no-pretrained", action="store_true", help="encoder from scratch")
    ap.add_argument("--objects", type=int, default=300,
                    help="training objects per generator (0: all)")  # fmt: skip
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--hours", type=float, default=None, help="stop (and save) after this long")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4, help="MLP head, or the DiT")
    ap.add_argument("--encoder-lr", type=float, default=1e-5, help="pretrained encoder")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000, help="steps of linear lr warm-up")
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "constant"],
                    help="the learning rates after the warm-up")  # fmt: skip
    ap.add_argument("--grad-clip", type=float, default=1.0, help="gradient norm (0: off)")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=3, help="hidden layers of the MLP head")
    ap.add_argument("--dit", default="DiT_mini", choices=sorted(DiT_models))
    ap.add_argument("--epsilon", action="store_true",
                    help="diffusion: predict the noise, as DI-PCG does, not the params")  # fmt: skip
    ap.add_argument("--ema-decay", type=float, default=0.9999, help="diffusion")
    ap.add_argument("--sampling-steps", default="100", help="diffusion: denoising steps")
    ap.add_argument("--eval-samples", type=int, default=4, help="diffusion: per image")
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--eval-views", type=int, default=480, help="per generator")
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument("--eval-only", action="store_true",
                    help="score <out>/last.pt again and write eval.json, without training")  # fmt: skip
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dino-checkpoint", default=str(DINO_CHECKPOINT))
    ap.add_argument("--cnn-checkpoint", default=str(CNN_CHECKPOINT))
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = args.device
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = ObjectViewsDataset(args.data, "train", args.generators, args.objects or None)
    tested = [n for n in train.generators if train.index[n].get("test", 0) > 0]
    test = ObjectViewsDataset(args.data, "held_out", tested) if tested else None
    rest = [n for n in train.generators if n not in tested]
    generators = load_generators(args.data)
    predicted = {
        g["id"]: torch.from_numpy(ParamEncoding(SCHEMAS[g["name"]]).predicted).to(device)
        for g in generators if g["name"] in train.generators
    }  # fmt: skip
    objects = len({(n, line.split("/")[0]) for n, line in train.items})
    print(f"train: {len(train)} views of {objects} objects, {len(train.generators)} generators; "
          f"held-out objects for {len(tested)} of them", flush=True)  # fmt: skip

    if args.head == "mlp":
        kw = {"hidden": args.hidden, "layers": args.layers, "freeze_encoder": args.freeze_encoder}
    else:
        kw = {"model": args.dit, "predict_xstart": not args.epsilon, "ema_decay": args.ema_decay,
              "sampling_steps": args.sampling_steps, "samples": args.eval_samples}  # fmt: skip
    net = build(args.encoder, [g["dim"] for g in generators], not args.no_pretrained,
                args.dino_checkpoint, args.cnn_checkpoint, head=args.head, **kw).to(device)  # fmt: skip
    groups = [{"params": net.head_parameters(), "lr": args.lr, "base": args.lr}]
    if not net.freeze_encoder:
        groups.append({"params": list(net.encoder.parameters()), "lr": args.encoder_lr,
                       "base": args.encoder_lr})  # fmt: skip
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    count = lambda ps: sum(p.numel() for p in ps if p.requires_grad)
    print(f"trainable params: {count(net.parameters()):,} "
          f"(head {count(net.head_parameters()):,})", flush=True)  # fmt: skip

    step = 0
    if args.eval_only and not (out / "last.pt").is_file():
        raise SystemExit(f"--eval-only: no checkpoint at {out / 'last.pt'}")
    if (args.resume or args.eval_only) and (out / "last.pt").is_file():
        ckpt = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
        if ckpt["generator_dims"] != [g["dim"] for g in generators]:
            raise SystemExit(f"{out / 'last.pt'} was trained with other generators or schemas")
        net.load_state_dict(ckpt["model"], strict=not net.freeze_encoder)
        opt.load_state_dict(ckpt["opt"])
        step = ckpt["step"]
        torch.manual_seed(args.seed + step)  # not the noise of the steps already made
        print(f"resumed {out / 'last.pt'} at step {step}", flush=True)

    def evaluate(at: int) -> None:
        res = {}
        if test is not None:
            res.update(evaluate_models(net, test, train, device, args.eval_views, args.seed))
        if rest:  # no held-out objects (yet): scored on the objects it trained on
            seen = ObjectViewsDataset(args.data, "train", rest, args.objects or None)
            res.update(evaluate_models(net, seen, train, device, args.eval_views, args.seed))
        res = {n: res[n] for n in train.generators if n in res}
        if not res:
            return
        print(f"step {at}, one clean view (*: scored on training objects):", flush=True)
        table = format_table(res).splitlines()
        marks = ["", *("*" if n in rest else "" for n in res), ""]
        print("\n".join(f"{line}{m}" for line, m in zip(table, marks, strict=True)), flush=True)
        (out / "eval.json").write_text(json.dumps(
            {"step": at, "held_out": tested, "on_training_objects": rest, "results": res}))  # fmt: skip

    if args.eval_only:
        evaluate(step)
        return
    net.train()
    log = (out / "log.jsonl").open("a")
    t0, running, seen_steps = time.time(), 0.0, 0
    done = step >= args.steps
    while not done:
        batches = epoch_batches(train.generator_ids, args.batch_size, args.seed, step)
        loader = DataLoader(train, batch_sampler=batches, num_workers=args.workers,
                            pin_memory=device.startswith("cuda"))  # fmt: skip
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            x = batch["x"].to(device)
            g = batch["generator"].to(device)
            mask = batch["x_mask"].to(device) * predicted[int(g[0])]
            for group in opt.param_groups:
                scale = lr_scale(step, args.warmup, args.steps, args.schedule)
                group["lr"] = group["base"] * scale
            loss = net.loss(images, g, x, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
            net.after_step(step)
            step += 1
            running += loss.item()
            seen_steps += 1
            if step % 100 == 0:
                rec = {"step": step, "loss": running / seen_steps, "s": round(time.time() - t0)}
                print(json.dumps(rec), flush=True)
                log.write(json.dumps(rec) + "\n")
                log.flush()
                running, seen_steps = 0.0, 0
            out_of_time = args.hours is not None and time.time() - t0 > args.hours * 3600
            done = step >= args.steps or out_of_time
            if step % args.eval_every == 0 or done:
                evaluate(step)
            if step % args.save_every == 0 or done:
                save(out, net, opt, step, args, generators, train.generators)
            if done:
                why = "time limit; continue with --resume" if step < args.steps else "done"
                print(f"saved {out / 'last.pt'} at step {step} ({why})", flush=True)
                break


if __name__ == "__main__":
    main()
