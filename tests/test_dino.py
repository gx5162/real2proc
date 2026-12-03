"""DINOv2 loads offline from the pinned submodule and local weights."""

import pytest

torch = pytest.importorskip("torch")

from real2proc.inverse.dino import DEFAULT_CHECKPOINT, DINOV2_REPO, load_dinov2


def test_missing_checkpoint_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model checkpoints"):
        load_dinov2(checkpoint=tmp_path / "nope.pth")


def test_missing_repo_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="submodule"):
        load_dinov2(repo=tmp_path)


@pytest.mark.skipif(
    not (DINOV2_REPO / "hubconf.py").is_file() or not DEFAULT_CHECKPOINT.is_file(),
    reason="needs third_party/dinov2 and data/checkpoints/dinov2/dinov2_vitb14_pretrain.pth",
)
def test_load_dinov2_patch_tokens():
    model = load_dinov2()
    assert not model.training and model.patch_size == 14
    with torch.no_grad():
        tokens = model.get_intermediate_layers(torch.zeros(1, 3, 224, 224))[0]
    assert tokens.shape == (1, 256, 768) and torch.isfinite(tokens).all()
