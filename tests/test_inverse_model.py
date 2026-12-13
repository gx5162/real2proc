"""Shared multi-generator DiT (inverse/dipcg, real2proc edits) and its data loading
(inverse/data/objects.py). CPU only; needs torch + timm."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from real2proc.inverse.dipcg.diffusion import create_diffusion
from real2proc.inverse.dipcg.diffusion.gaussian_diffusion import mean_flat
from real2proc.inverse.dipcg.models import DiT_tiny, MultiHeadCrossAttention

DIMS = [3, 5, 3]  # generators 0 and 2 have the same length


def _dit(**kw):
    torch.manual_seed(0)
    model = DiT_tiny(condition_channels=8, **kw).eval()
    for p in model.parameters():  # zero-initialized output layers would hide differences
        torch.nn.init.normal_(p, std=0.1)
    return model


def _inputs(B, T, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 1, T, generator=g)
    t = torch.randint(0, 1000, (B,), generator=g)
    y = torch.randn(B, 4, 8, generator=g)
    return x, t, y


def test_cross_attention_matches_per_sample_attention():
    torch.manual_seed(0)
    attn = MultiHeadCrossAttention(12, 3).eval()
    x, cond = torch.randn(2, 5, 12), torch.randn(2, 7, 12)
    out = attn(x, cond)
    for b in range(2):  # reference: plain softmax attention, sample by sample
        q = attn.q_linear(x[b]).view(5, 3, 4).transpose(0, 1)
        k, v = attn.kv_linear(cond[b]).view(7, 2, 3, 4).unbind(1)
        k, v = k.transpose(0, 1), v.transpose(0, 1)
        w = torch.softmax(q @ k.transpose(1, 2) / 2.0, -1)
        ref = attn.proj((w @ v).transpose(0, 1).reshape(5, 12))
        torch.testing.assert_close(out[b], ref, atol=1e-5, rtol=1e-5)


def test_single_generator_model_is_unchanged():
    model = _dit(input_size=6)
    x, t, y = _inputs(2, 6)
    assert model(x, t, y).shape == (2, 2, 6)  # learn_sigma: eps and variance
    assert not hasattr(model, "slot_embed")


def test_shared_model_shapes_and_checks():
    model = _dit(generator_dims=DIMS)
    assert model.input_size == 5 and model.slot_embed.num_embeddings == sum(DIMS)
    assert model.slot_offsets.tolist() == [0, 3, 8]
    for gid, T in enumerate(DIMS):
        x, t, y = _inputs(2, T)
        assert model(x, t, y, generator=torch.full((2,), gid)).shape == (2, 2, T)
    x, t, y = _inputs(2, 3)
    with pytest.raises(ValueError, match="does not match"):
        model(x, t, y, generator=torch.tensor([1, 1]))
    with pytest.raises(ValueError, match="required"):
        model(x, t, y)


def test_generator_identity_reaches_the_output():
    model = _dit(generator_dims=DIMS)
    x, t, y = _inputs(2, 3)
    out0 = model(x, t, y, generator=torch.zeros(2, dtype=torch.long))
    out2 = model(x, t, y, generator=torch.full((2,), 2))
    assert not torch.allclose(out0, out2)  # same length, different generator

    # slot embeddings are per (generator, slot): changing generator 2's rows (8..10)
    # changes generator 2's output only
    with torch.no_grad():
        model.slot_embed.weight[8:11] += 1.0
    torch.testing.assert_close(model(x, t, y, generator=torch.zeros(2, dtype=torch.long)), out0)
    assert not torch.allclose(model(x, t, y, generator=torch.full((2,), 2)), out2)


def test_masked_loss_ignores_masked_slots():
    assert mean_flat(torch.tensor([[1.0, 3.0, 100.0]]), torch.tensor([[1.0, 1.0, 0.0]])) == 2.0
    diffusion = create_diffusion(timestep_respacing="")
    B, T = 4, 6
    mask = torch.ones(B, 1, T)
    mask[:, :, 4:] = 0
    x0 = torch.rand(B, 1, T) * 2 - 1
    noise = torch.randn(B, 1, T)
    t = torch.tensor([0, 10, 500, 999])  # t = 0: decoder NLL term, else KL term
    out = torch.randn(B, 2, T)  # [eps, variance] prediction

    def loss(pred, mask=mask):
        return diffusion.training_losses(
            lambda x, t, **kw: pred, x0, t, noise=noise, loss_mask=mask
        )["loss"]

    for ch in (0, 1):  # the mse (eps) and the vb (variance) terms are both masked
        masked = out.clone()
        masked[:, ch, 4:] += 3.0  # change the prediction on masked slots only
        torch.testing.assert_close(loss(out), loss(masked))
        unmasked = out.clone()
        unmasked[:, ch, 0] += 3.0
        assert not torch.allclose(loss(out), loss(unmasked))
    assert not torch.allclose(loss(out), loss(out, mask=None))


def test_masked_training_step_gives_no_gradient_from_masked_slots():
    model = _dit(generator_dims=DIMS)
    diffusion = create_diffusion(timestep_respacing="")
    x, t, y = _inputs(2, 5)
    g = torch.ones(2, dtype=torch.long)
    mask = torch.ones(2, 1, 5)
    mask[:, :, 3:] = 0
    out = model(x, t, y, generator=g)
    out.retain_grad()

    def frozen(*a, **kw):
        return out

    diffusion.training_losses(frozen, x, t, loss_mask=mask)["loss"].mean().backward()
    assert (out.grad[:, :, 3:] == 0).all() and (out.grad[:, :, :3] != 0).any()


# ---------------------------------------------------------------- data


def test_generator_batch_sampler():
    from real2proc.inverse.data.objects import GeneratorBatchSampler

    ids = np.array([0] * 7 + [3] * 5 + [1] * 2)
    s = GeneratorBatchSampler(ids, batch_size=3)
    batches = list(s)
    assert len(batches) == len(s) == 3 + 2 + 1
    assert sorted(i for b in batches for i in b) == list(range(len(ids)))
    assert all(len(set(ids[b])) == 1 for b in batches)
    assert len(GeneratorBatchSampler(ids, 3, drop_last=True)) == 2 + 1 + 0


def _fake_dataset(root, names=("box", "drawer"), n=2, views=2):
    """DI-PCG layout as written by datagen (params from the schema prior, flat images)."""
    from PIL import Image

    from real2proc.inverse.encoding import ParamEncoding
    from real2proc.procgen.schema import SCHEMAS
    from real2proc.synth.objects.datagen import build_index

    rng = np.random.default_rng(0)
    for name in names:
        enc = ParamEncoding(SCHEMAS[name])
        lines = []
        for i in range(n):
            sid = f"1_{i:03d}"
            d = root / name / sid
            d.mkdir(parents=True)
            x = rng.uniform(-1, 1, enc.dim).astype(np.float32)
            meta = {"generator": name, "encoding": enc.fingerprint, "x": x.tolist(),
                    "x_mask": np.ones(enc.dim).tolist()}  # fmt: skip
            (d / "sample.json").write_text(json.dumps(meta))
            for v in range(views):
                rgba = np.zeros((32, 32, 4), np.uint8)
                rgba[8:24, 8:24] = [255, 0, 0, 255]
                Image.fromarray(rgba).save(d / f"{sid}_{v:02d}.png")
                lines.append(f"{sid}/{sid}_{v:02d}.png")
        (root / name / "manifests").mkdir()
        (root / name / "manifests" / "train_1.txt").write_text("\n".join(lines) + "\n")
    return build_index(root)


def test_object_views_dataset(tmp_path):
    from torch.utils.data import DataLoader

    from real2proc.inverse.data.objects import GeneratorBatchSampler, ObjectViewsDataset

    index = _fake_dataset(tmp_path)
    ids = {g["name"]: g["id"] for g in index["generators"]}
    dims = {g["name"]: g["dim"] for g in index["generators"]}
    ds = ObjectViewsDataset(tmp_path, "train")
    assert ds.generators == ["box", "drawer"] and len(ds) == 8
    it = ds[0]
    assert it["image"].shape == (3, 224, 224) and it["generator"] == ids["box"]
    assert it["x"].shape == (dims["box"],)
    corner = it["image"][:, 0, 0] * np.array([0.229, 0.224, 0.225]) + [0.485, 0.456, 0.406]
    np.testing.assert_allclose(corner, 1.0, atol=1e-5)  # transparent -> white background

    loader = DataLoader(ds, batch_sampler=GeneratorBatchSampler(ds.generator_ids, 3))
    for b in loader:
        g = int(b["generator"][0])
        assert (b["generator"] == g).all()
        name = next(n for n, i in ids.items() if i == g)
        assert b["x"].shape[1] == dims[name]

    gfile = tmp_path / "generators.json"
    data = json.loads(gfile.read_text())
    for g in data["generators"]:
        g["encoding"] = "0" * 16
    gfile.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="encoded with"):
        ObjectViewsDataset(tmp_path, "train")


def test_max_objects_keeps_the_first_objects(tmp_path):
    from real2proc.inverse.data.objects import ObjectViewsDataset

    _fake_dataset(tmp_path, n=4, views=2)
    full = ObjectViewsDataset(tmp_path, "train")
    ds = ObjectViewsDataset(tmp_path, "train", max_objects=3)
    assert len(full) == 2 * 4 * 2 and len(ds) == 2 * 3 * 2
    assert {line.split("/")[0] for _, line in ds.items} == {"1_000", "1_001", "1_002"}
    x, mask = ds.object_labels("box")
    assert x.shape == mask.shape == (3, ds.index["box"]["dim"])
    np.testing.assert_allclose(x[0], ds[0]["x"])  # one row per object, in id order


def test_held_out_is_val_and_test_together(tmp_path):
    from real2proc.inverse.data.objects import ObjectViewsDataset
    from real2proc.synth.objects.datagen import build_index

    _fake_dataset(tmp_path, names=("box",), n=6, views=2)
    manifests = tmp_path / "box" / "manifests"
    lines = (manifests / "train_1.txt").read_text().split()
    (manifests / "train_1.txt").write_text("\n".join(lines[:4]) + "\n")  # 2 objects
    (manifests / "test_2.txt").write_text("\n".join(lines[4:]) + "\n")  # 4 objects
    build_index(tmp_path)
    parts = {s: ObjectViewsDataset(tmp_path, s) for s in ("train", "val", "test", "held_out")}
    lines_of = {s: [line for _, line in ds.items] for s, ds in parts.items()}
    assert [len(lines_of[s]) for s in ("train", "val", "test", "held_out")] == [4, 4, 4, 8]
    assert lines_of["held_out"] == lines[4:]  # the list file's order
    assert sorted(lines_of["val"] + lines_of["test"]) == sorted(lines_of["held_out"])
