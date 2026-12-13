"""The models of the architecture ablation and their trainer (inverse/ablation.py,
scripts/train_ablation.py)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from real2proc.inverse.ablation import (
    DiffusionNet,
    RegressionNet,
    TinyEncoder,
    build,
    evaluate_models,
    format_table,
    masked_mse,
    predict,
)
from tests.test_inverse_model import _fake_dataset

DIMS = [3, 5, 3]
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "train_ablation.py"


def test_regression_net_shapes_and_generator():
    torch.manual_seed(0)
    net = build("tiny", DIMS, hidden=16, layers=2)
    images = torch.randn(4, 3, 224, 224)
    for g, d in enumerate(DIMS):
        assert net(images, torch.full((4,), g)).shape == (4, d)
    # generators 0 and 2 have the same dim but their own embedding and output layer
    assert not torch.allclose(net(images, torch.zeros(4, dtype=torch.long)),
                              net(images, torch.full((4,), 2)))  # fmt: skip
    with pytest.raises(ValueError, match="one generator"):
        net(images, torch.tensor([0, 0, 1, 0]))
    with pytest.raises(ValueError, match="unknown encoder"):
        build("mlp", DIMS)


def test_frozen_encoder_gets_no_gradient():
    torch.manual_seed(0)
    net = RegressionNet(TinyEncoder(), TinyEncoder.dim, DIMS, hidden=16, freeze_encoder=True)
    net.train()
    assert not net.encoder.training  # stays in eval mode
    loss = net(torch.randn(2, 3, 224, 224), torch.zeros(2, dtype=torch.long)).sum()
    loss.backward()
    assert all(p.grad is None for p in net.encoder.parameters())
    assert all(p.grad is not None for p in net.inp.parameters())
    assert len(net.head_parameters()) == len(list(net.parameters())) - len(
        list(net.encoder.parameters())
    )


def test_cnn_encoder_keeps_its_batch_norm_statistics():
    pytest.importorskip("torchvision")
    torch.manual_seed(0)
    net = build("cnn", DIMS, pretrained=False, hidden=16)
    net.train()
    bn = net.encoder.model.bn1
    before = bn.running_mean.clone()
    out = net(torch.randn(2, 3, 64, 64), torch.ones(2, dtype=torch.long))
    assert out.shape == (2, DIMS[1]) and not bn.training
    assert torch.equal(bn.running_mean, before)
    out.sum().backward()  # its weights are still trained
    assert net.encoder.model.conv1.weight.grad is not None


def test_diffusion_net_trains_the_dit_and_samples_from_the_ema():
    torch.manual_seed(0)
    net = build("tiny", DIMS, head="diffusion", model="DiT_tiny", sampling_steps=3, samples=2)
    assert isinstance(net, DiffusionNet)
    net.train()
    images, g = torch.randn(4, 3, 224, 224), torch.ones(4, dtype=torch.long)
    x, mask = torch.rand(4, DIMS[1]) * 2 - 1, torch.ones(4, DIMS[1])
    loss = net.loss(images, g, x, mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in [*net.encoder.parameters(), *net.ema.parameters()])
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.dit.parameters())

    opt = torch.optim.AdamW(net.head_parameters(), lr=1e-2)
    opt.step()
    ema_before = net.ema.final_layer.linear.weight.clone()
    net.after_step(0)  # decay 1 / 10 at step 0: the EMA moves most of the way to the DiT
    assert not torch.equal(net.ema.final_layer.linear.weight, ema_before)

    samples = predict(net, images.numpy(), 1, "cpu", seed=5)
    assert samples.shape == (4, 2, DIMS[1]) and np.abs(samples).max() <= 1
    state = torch.random.get_rng_state()
    np.testing.assert_array_equal(samples, predict(net, images.numpy(), 1, "cpu", seed=5))
    assert torch.equal(state, torch.random.get_rng_state())  # the caller's stream is untouched
    with pytest.raises(ValueError, match="vit encoder"):
        build("cnn", DIMS, head="diffusion")
    with pytest.raises(ValueError, match="unknown head"):
        build("tiny", DIMS, head="gan")


def test_masked_mse_ignores_masked_slots():
    pred = torch.tensor([[0.0, 5.0, 1.0]])
    x = torch.tensor([[1.0, 0.0, 1.0]])
    assert masked_mse(pred, x, torch.tensor([[1.0, 0.0, 1.0]])).item() == pytest.approx(0.5)
    assert masked_mse(pred, x, torch.zeros(1, 3)).item() == 0.0


def test_evaluate_models_scores_an_exact_model(tmp_path):
    """A model that returns the truth has skill 1 on every slot; one that returns the
    median has skill 0."""
    from real2proc.inverse.data.objects import ObjectViewsDataset

    _fake_dataset(tmp_path, n=8, views=2)
    ds = ObjectViewsDataset(tmp_path, "train")

    class Oracle(torch.nn.Module):
        def __init__(self, median: bool):
            super().__init__()
            self.median, self.calls = median, 0

        def forward(self, images, generator):
            name = next(n for n in ds.generators if ds.index[n]["id"] == int(generator[0]))
            x, _ = ds.object_labels(name)
            rows = np.flatnonzero(ds.generator_ids == int(generator[0]))[: len(images)]
            if self.median:
                return torch.from_numpy(np.tile(np.median(x, 0), (len(images), 1)))
            return torch.from_numpy(np.stack([ds[int(i)]["x"] for i in rows]))

    exact = evaluate_models(Oracle(False), ds, ds, "cpu", max_views=1000)
    assert set(exact) == {"box", "drawer"}
    for r in exact.values():
        assert r["slots"] > 0 and r["views"] == 16 and r["mae"] == pytest.approx(0, abs=1e-6)
        scalar = [row for row in r["rows"] if row["kind"] != "onehot"]
        assert all(row["skill"] == pytest.approx(1.0, abs=1e-5) for row in scalar)
    guess = evaluate_models(Oracle(True), ds, ds, "cpu", max_views=1000)
    for r in guess.values():
        scalar = [row for row in r["rows"] if row["kind"] != "onehot"]
        assert all(abs(row["skill"]) < 1e-5 for row in scalar)
    table = format_table(exact)
    assert "drawer" in table and table.splitlines()[-1].startswith("all")


def test_train_ablation_script(tmp_path):
    """Trains, evaluates, saves, and continues from the checkpoint."""
    data, out = tmp_path / "data", tmp_path / "out"
    _fake_dataset(data, n=6, views=2)
    cmd = [sys.executable, str(SCRIPT), str(data), "--encoder", "tiny", "--objects", "5",
           "--batch-size", "4", "--eval-every", "4", "--save-every", "4", "--hidden", "16",
           "--warmup", "2", "--workers", "0", "--device", "cpu", "--out", str(out)]  # fmt: skip
    run = subprocess.run([*cmd, "--steps", "6"], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-3000:]
    assert "train: 20 views of 10 objects, 2 generators" in run.stdout
    ckpt = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 6 and ckpt["format"] == "ablation-1"
    assert ckpt["trained"] == ["box", "drawer"]
    res = json.loads((out / "eval.json").read_text())
    assert res["step"] == 6 and res["on_training_objects"] == ["box", "drawer"]
    assert set(res["results"]) == {"box", "drawer"}

    run = subprocess.run([*cmd, "--steps", "8", "--resume"], capture_output=True, text=True,
                         check=False)  # fmt: skip
    assert run.returncode == 0, run.stderr[-3000:]
    assert "resumed" in run.stdout
    assert torch.load(out / "last.pt", map_location="cpu", weights_only=False)["step"] == 8


def test_train_ablation_script_eval_only(tmp_path):
    """--eval-only scores the saved model again: same table, checkpoint untouched."""
    data, out = tmp_path / "data", tmp_path / "out"
    _fake_dataset(data, n=6, views=2)
    cmd = [sys.executable, str(SCRIPT), str(data), "--encoder", "tiny", "--objects", "5",
           "--batch-size", "4", "--hidden", "16", "--warmup", "2", "--workers", "0",
           "--device", "cpu", "--steps", "6", "--out", str(out)]  # fmt: skip
    run = subprocess.run([*cmd, "--eval-only"], capture_output=True, text=True, check=False)
    assert run.returncode != 0 and "no checkpoint" in run.stderr

    run = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-3000:]
    first = json.loads((out / "eval.json").read_text())
    saved = (out / "last.pt").read_bytes()
    log = (out / "log.jsonl").read_text()
    (out / "eval.json").unlink()

    run = subprocess.run([*cmd, "--eval-only"], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-3000:]
    assert "step 6, one clean view" in run.stdout
    assert json.loads((out / "eval.json").read_text()) == first
    assert (out / "last.pt").read_bytes() == saved
    assert (out / "log.jsonl").read_text() == log


def _train(data, out, *extra):
    cmd = [sys.executable, str(SCRIPT), str(data), "--encoder", "tiny", "--batch-size", "4",
           "--eval-every", "100", "--save-every", "100", "--hidden", "16", "--warmup", "2",
           "--workers", "0", "--device", "cpu", "--out", str(out), *extra]  # fmt: skip
    run = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr[-3000:]
    return torch.load(out / "last.pt", map_location="cpu", weights_only=False)


def test_same_seed_same_model_also_when_cut_into_jobs(tmp_path):
    """The comparison rests on it: one seed gives one sequence of batches and one model,
    whether the steps are made in one job or in several."""
    data = tmp_path / "data"
    _fake_dataset(data, n=5, views=2)  # 2 generators x 10 views: 6 batches an epoch
    a = _train(data, tmp_path / "a", "--steps", "9", "--seed", "3")
    b = _train(data, tmp_path / "b", "--steps", "9", "--seed", "3")
    for k, v in a["model"].items():
        assert torch.equal(v, b["model"][k]), k
    cut = ("--steps", "9", "--seed", "3", "--resume")
    assert _train(data, tmp_path / "c", *cut, "--hours", "0")["step"] == 1  # out of time
    assert _train(data, tmp_path / "c", *cut, "--hours", "0")["step"] == 2
    c = _train(data, tmp_path / "c", *cut)
    assert c["step"] == 9
    for k, v in a["model"].items():
        torch.testing.assert_close(v, c["model"][k], rtol=1e-5, atol=1e-6, msg=k)
    other = _train(data, tmp_path / "d", "--steps", "9", "--seed", "4")
    assert any(not torch.equal(v, other["model"][k]) for k, v in a["model"].items())


def test_train_ablation_script_diffusion_head(tmp_path):
    data, out = tmp_path / "data", tmp_path / "out"
    _fake_dataset(data, n=6, views=2)
    ckpt = _train(data, out, "--head", "diffusion", "--dit", "DiT_tiny", "--steps", "3",
                  "--sampling-steps", "3", "--eval-samples", "2", "--weight-decay", "0",
                  "--schedule", "constant", "--grad-clip", "0", "--objects", "5")  # fmt: skip
    assert ckpt["step"] == 3 and ckpt["args"]["head"] == "diffusion"
    keys = set(ckpt["model"])
    assert any(k.startswith("dit.") for k in keys) and any(k.startswith("ema.") for k in keys)
    assert not any(k.startswith("encoder.") for k in keys)  # frozen: not saved
    res = json.loads((out / "eval.json").read_text())
    assert set(res["results"]) == {"box", "drawer"}
    assert _train(data, out, "--head", "diffusion", "--dit", "DiT_tiny", "--steps", "4",
                  "--sampling-steps", "3", "--eval-samples", "2", "--resume")["step"] == 4  # fmt: skip
