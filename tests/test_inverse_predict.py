"""Stage C inference on an untrained tiny DiT checkpoint: loading, sampling, the medoid
pick, params.json, and run_inverse.py on a hand-made scene. Needs torch and the DINOv2
checkpoint; the export test also needs bpy / Infinigen."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from real2proc.inverse.dino import DEFAULT_CHECKPOINT as DINO_CHECKPOINT
from real2proc.inverse.encoding import ParamEncoding
from real2proc.inverse.predict import medoid
from real2proc.io.instances import Instances, KeyframeView, ObjectInstance
from real2proc.io.programs import ObjectParams, Programs
from real2proc.procgen.schema import SCHEMAS

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TRAINED = ["box", "cabinet"]
needs_dino = pytest.mark.skipif(not DINO_CHECKPOINT.is_file(), reason="no DINOv2 checkpoint")


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    """An untrained DiT_tiny saved like train_inverse.py saves its checkpoints."""
    from real2proc.inverse.dipcg.models import DiT_models

    names = ["box", "cabinet", "trash"]  # trash: in the model, but not trained
    gens = []
    for i, n in enumerate(names):
        enc = ParamEncoding(SCHEMAS[n])
        gens.append({"name": n, "id": i, "dim": enc.dim, "encoding": enc.fingerprint})
    dims = [g["dim"] for g in gens]
    torch.manual_seed(0)
    model = DiT_models["DiT_tiny"](condition_channels=768, generator_dims=dims)
    path = tmp_path_factory.mktemp("ckpt") / "last.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "ema": model.state_dict(),
            "args": {"model": "DiT_tiny"},
            "generator_dims": dims,
            "generators": gens,
            "trained": TRAINED,
        },
        path,
    )
    return path


@pytest.fixture(scope="module")
def model(checkpoint):
    from real2proc.inverse.predict import InverseModel

    return InverseModel(checkpoint, DEVICE, sampling_steps=5)


def _crop(seed=0, size=96):
    rng = np.random.default_rng(seed)
    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[20:80, 25:70, :3] = rng.integers(60, 200, 3)
    rgba[20:80, 25:70, 3] = 255
    return rgba


def test_medoid():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [0.4, 0.1], [9.0, 9.0]])
    assert medoid(pts) == 2


@needs_dino
def test_predict(model):
    assert model.covers("cabinet") and not model.covers("trash")
    pred = model.predict([_crop(0), _crop(1)], "cabinet", num_samples=3, seed=0)
    enc = ParamEncoding(SCHEMAS["cabinet"])
    assert pred.samples.shape == (6, enc.dim) and pred.view in (0, 1)
    SCHEMAS["cabinet"].validate(pred.params)  # any vector decodes to valid params
    assert pred.params == enc.decode(pred.x) and pred.spread >= 0
    # same seed, same samples
    again = model.predict([_crop(0), _crop(1)], "cabinet", num_samples=3, seed=0)
    np.testing.assert_allclose(again.samples, pred.samples, atol=1e-5)
    with pytest.raises(ValueError, match="not trained"):
        model.predict([_crop()], "trash")


def test_refuses_changed_schema(checkpoint, tmp_path):
    from real2proc.inverse.predict import InverseModel

    ckpt = torch.load(checkpoint, weights_only=False)
    ckpt["generators"][1]["encoding"] = "0000000000000000"
    torch.save(ckpt, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="retrain"):
        InverseModel(tmp_path / "old.pt", DEVICE)
    del ckpt["generators"]
    torch.save(ckpt, tmp_path / "older.pt")
    with pytest.raises(ValueError, match="no generator list"):
        InverseModel(tmp_path / "older.pt", DEVICE)


def test_programs_roundtrip(tmp_path):
    params = ParamEncoding(SCHEMAS["box"]).decode(np.zeros(ParamEncoding(SCHEMAS["box"]).dim))
    progs = Programs(
        "ckpt.pt", [ObjectParams(3, "box", params, 0, "crops/3/1.png", 0.5, 8, [0.1])], {1: "why"}
    )
    progs.save(tmp_path)
    back = Programs.load(tmp_path)
    assert back == progs and back.get(3).params == params and back.get(0) is None
    SCHEMAS["box"].validate(back.get(3).params)  # params survive JSON


def _scene(tmp_path):
    """Stage B output with a cabinet (2 crops) and a trash can (model not trained on it)."""
    from PIL import Image

    objs = []
    for oid, gen in enumerate(["cabinet", "trash"]):
        crops = []
        for k in range(2):
            path = f"crops/{oid}/{k:06d}.png"
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(_crop(k)).save(tmp_path / path)
            crops.append(path)
        objs.append(
            ObjectInstance(
                oid,
                gen,
                1.0,
                {gen: 1.0},
                [gen],
                10,
                0.9,
                [KeyframeView(0, 0.9, [0, 0, 1, 1], 0.1)],
                crops,
            )
        )
    Instances([0], (8, 8), (8, 8), objs, np.zeros((2, 1, 8, 8), bool)).save(tmp_path)


@needs_dino
def test_run_inverse_script(checkpoint, tmp_path):
    _scene(tmp_path)
    script = Path(__file__).parents[1] / "scripts/run_inverse.py"
    cmd = [sys.executable, str(script), str(tmp_path), "--checkpoint", str(checkpoint),
           "--device", DEVICE, "--num-samples", "2", "--sampling-steps", "3"]  # fmt: skip
    out = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stderr
    progs = Programs.load(tmp_path)
    assert [o.id for o in progs.objects] == [0] and "trash" in progs.skipped[1]
    o = progs.get(0)
    assert o.generator == "cabinet" and o.num_samples == 4 and o.view.startswith("crops/0/")
    SCHEMAS["cabinet"].validate(o.params)
    assert json.loads((tmp_path / "params.json").read_text())["checkpoint"] == str(checkpoint)
    again = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert "skipping" in again.stdout


def test_missing_checkpoint(tmp_path):
    from real2proc.inverse.predict import InverseModel

    with pytest.raises(FileNotFoundError, match="train_inverse"):
        InverseModel(tmp_path / "nope.pt", DEVICE)


def test_export_predicted_params(tmp_path):
    pytest.importorskip("bpy")
    from real2proc.procgen.export import export_asset

    enc = ParamEncoding(SCHEMAS["box"])
    params = enc.decode(np.random.default_rng(0).uniform(-1, 1, enc.dim))
    path = export_asset("box", params, tmp_path / "box", fmt="urdf")
    assert path.is_file() and (tmp_path / "box" / "params.json").is_file()
