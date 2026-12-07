"""Stage A (geometry): geometry.npz format, back-projection, keyframes, VGGT.

The VGGT model test skips without the vggt package, a checkpoint, or a GPU.
"""

from pathlib import Path

import numpy as np
import pytest

from real2proc.geometry.frames import load_frames, read_frames, save_frames, uniform_ids
from real2proc.geometry.unproject import (
    confidence_mask,
    point_cloud,
    project_points,
    save_ply,
    unproject_depth,
)
from real2proc.io.geometry import Geometry, to_first_camera_frame

H, W = 24, 32


def _rot(axis, angle):
    c, s = np.cos(angle), np.sin(angle)
    i, j = [k for k in range(3) if k != axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def _camera(R, t, f=30.0):
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    return K, np.hstack([R, np.asarray(t, float)[:, None]])


def _geometry(n=3, seed=0, **kw):
    rng = np.random.default_rng(seed)
    Ks, Es = zip(*[_camera(_rot(1, 0.1 * i), [0.2 * i, 0, 0]) for i in range(n)])
    fields = {
        "frame_ids": np.arange(n) * 10,
        "image_size": (H, W),
        "intrinsics": np.stack(Ks),
        "extrinsics": np.stack(Es),
        "depth": rng.uniform(1, 3, (n, H, W)),
        "depth_conf": rng.uniform(1, 5, (n, H, W)),
    }
    fields.update(kw)
    return Geometry(**fields)


# --- geometry.npz -------------------------------------------------------------------------


def test_save_load_roundtrip(tmp_path):
    g = _geometry(scale=2.5, gravity=[0, -1, 0])
    g.save(tmp_path / "geometry.npz")
    h = Geometry.load(tmp_path / "geometry.npz")
    for name in ("frame_ids", "intrinsics", "extrinsics", "depth", "depth_conf", "gravity"):
        np.testing.assert_array_equal(getattr(h, name), getattr(g, name))
    assert h.image_size == (H, W) and h.scale == 2.5


def test_save_load_without_gravity(tmp_path):
    _geometry().save(tmp_path / "g.npz")
    assert Geometry.load(tmp_path / "g.npz").gravity is None


def test_load_rejects_other_version(tmp_path):
    g = _geometry()
    g.save(tmp_path / "g.npz")
    with np.load(tmp_path / "g.npz") as f:
        data = dict(f)
    data["version"] = np.int32(99)
    np.savez(tmp_path / "g.npz", **data)
    with pytest.raises(ValueError, match="version 99"):
        Geometry.load(tmp_path / "g.npz")


@pytest.mark.parametrize(
    "bad",
    [
        {"depth": np.ones((3, H, W + 1))},
        {"intrinsics": np.ones((2, 3, 3))},
        {"extrinsics": np.ones((3, 4, 4))},
        {"frame_ids": np.arange(4)},
        {"gravity": np.ones(4)},
        {"scale": 0.0},
    ],
)
def test_validation(bad):
    with pytest.raises(ValueError):
        _geometry(**bad)


def test_camera_to_world_inverts_extrinsics():
    g = _geometry()
    E = np.tile(np.eye(4), (g.num_frames, 1, 1))
    E[:, :3] = g.extrinsics
    np.testing.assert_allclose(g.camera_to_world() @ E, np.tile(np.eye(4), (3, 1, 1)), atol=1e-5)


def test_metric_scales_depth_and_translation():
    g = _geometry(scale=2.0)
    m = g.metric()
    assert m.scale == 1.0
    np.testing.assert_allclose(m.depth, 2 * g.depth)
    np.testing.assert_allclose(m.extrinsics[:, :, 3], 2 * g.extrinsics[:, :, 3])
    np.testing.assert_allclose(m.extrinsics[:, :, :3], g.extrinsics[:, :, :3])
    np.testing.assert_allclose(m.camera_centers(), 2 * g.camera_centers(), atol=1e-5)


def test_to_first_camera_frame():
    def to4(e):
        return np.vstack([e, [0, 0, 0, 1]])

    # cameras in an arbitrary world frame (camera 0 is not the identity)
    E = np.stack(
        [_camera(_rot(2, 0.7) @ _rot(1, 0.3 * i), [1.0 + i, -2.0, 0.5])[1] for i in range(3)]
    )
    out = to_first_camera_frame(E)
    np.testing.assert_allclose(out[0], np.hstack([np.eye(3), np.zeros((3, 1))]), atol=1e-6)
    # poses relative to camera 0 are unchanged
    for i in (1, 2):
        before = to4(E[i]) @ np.linalg.inv(to4(E[0]))
        np.testing.assert_allclose(to4(out[i]), before, atol=1e-5)


# --- back-projection ----------------------------------------------------------------------


def test_unproject_reprojects_to_pixels():
    g = _geometry()
    pts = unproject_depth(g.depth, g.intrinsics, g.extrinsics)
    assert pts.shape == (3, H, W, 3)
    v, u = np.mgrid[:H, :W]
    for i in range(3):
        uv, z = project_points(pts[i].reshape(-1, 3), g.intrinsics[i], g.extrinsics[i])
        np.testing.assert_allclose(uv, np.stack([u, v], -1).reshape(-1, 2), atol=1e-3)
        np.testing.assert_allclose(z, g.depth[i].ravel(), rtol=1e-5)


def test_unproject_consistent_across_views():
    """A plane seen from two cameras unprojects to the same world plane."""
    K, E0 = _camera(np.eye(3), [0, 0, 0])
    _, E1 = _camera(_rot(1, 0.2), [-0.3, 0, 0])
    Ks, Es = np.stack([K, K]), np.stack([E0, E1])
    # plane z_world = 2: depth for each pixel via ray-plane intersection
    v, u = np.mgrid[:H, :W]
    pix = np.stack([u, v, np.ones_like(u)], -1).astype(float)
    depths = []
    for E in Es:
        R, t = E[:, :3], E[:, 3]
        rays_w = (pix @ np.linalg.inv(K).T) @ R  # camera ray directions (z_cam = 1) in world
        center = -R.T @ t
        s = (2.0 - center[2]) / rays_w[..., 2]  # scale along the z_cam = 1 ray = depth
        depths.append(s)
    pts = unproject_depth(np.stack(depths), Ks, Es)
    np.testing.assert_allclose(pts[..., 2], 2.0, atol=1e-5)


def test_confidence_mask_and_point_cloud():
    g = _geometry()
    g.depth[0, 0, 0] = np.nan
    g.depth[0, 0, 1] = 0.0
    mask = confidence_mask(g, keep=1.0)
    assert not mask[0, 0, 0] and not mask[0, 0, 1] and mask.sum() == mask.size - 2
    half = confidence_mask(g, keep=0.5)
    assert abs(half.sum() / mask.sum() - 0.5) < 0.01

    images = np.zeros((3, H, W, 3), np.uint8)
    pts, colors = point_cloud(g, images, keep=1.0, stride=2)
    assert pts.shape[1] == 3 and colors.shape == pts.shape and len(pts) <= 3 * (H // 2) * (W // 2)


def test_save_ply(tmp_path):
    pts = np.random.default_rng(0).normal(size=(10, 3)).astype(np.float32)
    colors = np.full((10, 3), 200, np.uint8)
    save_ply(tmp_path / "p.ply", pts, colors)
    raw = (tmp_path / "p.ply").read_bytes()
    header, body = raw.split(b"end_header\n")
    assert b"element vertex 10" in header and len(body) == 10 * 15
    trimesh = pytest.importorskip("trimesh")
    cloud = trimesh.load(tmp_path / "p.ply")
    np.testing.assert_allclose(cloud.vertices, pts, atol=1e-6)


# --- keyframes ----------------------------------------------------------------------------


def test_uniform_ids():
    np.testing.assert_array_equal(uniform_ids(100, 5), [0, 25, 50, 74, 99])
    np.testing.assert_array_equal(uniform_ids(3, 10), [0, 1, 2])
    with pytest.raises(ValueError):
        uniform_ids(0, 5)


def _write_video(path, n=20):
    """Lossless-ish video whose frame i has mean brightness 10 * i."""
    cv2 = pytest.importorskip("cv2")
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (W * 2, H * 2))
    if not writer.isOpened():
        pytest.skip("no MJPG video writer")
    for i in range(n):
        writer.write(np.full((H * 2, W * 2, 3), 10 * i, np.uint8))
    writer.release()


def test_select_and_save_keyframes(tmp_path):
    from real2proc.geometry.frames import count_frames, select_keyframes

    video = tmp_path / "v.avi"
    _write_video(video)
    assert count_frames(video) == 20
    ids, images = select_keyframes(video, 4)
    np.testing.assert_array_equal(ids, [0, 6, 13, 19])
    for i, img in zip(ids, images):
        assert img.shape == (H * 2, W * 2, 3)
        assert abs(img.mean() - 10 * i) < 3  # right frame decoded

    save_frames(tmp_path / "frames", ids, images)
    assert min(p.name for p in (tmp_path / "frames").iterdir()) == "000000.png"
    np.testing.assert_array_equal(load_frames(tmp_path / "frames", ids), np.stack(images))


def test_read_frames_applies_rotation_tag(tmp_path):
    """A phone filming in landscape the other way round tags its video 180 degrees:
    frames come out the right way up."""
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    import cv2

    stored = tmp_path / "stored.avi"
    writer = cv2.VideoWriter(str(stored), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 32))
    for _ in range(3):
        img = np.zeros((32, 64, 3), np.uint8)
        img[:16] = 255  # top half white, as stored
        writer.write(img)
    writer.release()
    video = tmp_path / "tagged.mov"
    subprocess.run(["ffmpeg", "-v", "error", "-display_rotation", "180", "-i", str(stored),
                    "-c", "copy", str(video)], check=True)  # fmt: skip
    (img,) = read_frames(video, [1])
    assert img.shape == (32, 64, 3)
    assert img[16:].mean() > 200 and img[:16].mean() < 50  # turned upside down


def test_read_frames_past_end(tmp_path):
    video = tmp_path / "v.avi"
    _write_video(video, n=5)
    with pytest.raises(ValueError, match="frame 9"):
        read_frames(video, [1, 9])


# --- VGGT ---------------------------------------------------------------------------------

CHECKPOINT = Path(__file__).resolve().parents[1] / "data/checkpoints/vggt/model.pt"


@pytest.mark.parametrize(
    ("hw", "expected"),
    [((1080, 1920), (294, 518)), ((480, 640), (392, 518)), ((1920, 1080), (518, 518))],
)
def test_preprocess_shapes(hw, expected):
    pytest.importorskip("torch")
    from real2proc.geometry.vggt import preprocess

    images = [np.zeros((*hw, 3), np.uint8)] * 2
    tensor, frames = preprocess(images)
    assert tensor.shape == (2, 3, *expected)
    assert frames.shape == (2, *expected, 3) and frames.dtype == np.uint8


def test_preprocess_matches_vggt_loader(tmp_path):
    pytest.importorskip("vggt")
    from PIL import Image
    from vggt.utils.load_fn import load_and_preprocess_images

    from real2proc.geometry.vggt import preprocess

    im = np.random.default_rng(0).integers(0, 256, (1920, 1080, 3), dtype=np.uint8)
    Image.fromarray(im).save(tmp_path / "a.png")
    ref = load_and_preprocess_images([str(tmp_path / "a.png")])
    tensor, _ = preprocess([im])
    assert tensor.shape == ref.shape and float((tensor - ref).abs().max()) == 0.0


@pytest.fixture(scope="module")
def vggt_model():
    torch = pytest.importorskip("torch")
    pytest.importorskip("vggt")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    if not CHECKPOINT.is_file():
        pytest.skip(f"no checkpoint at {CHECKPOINT}")
    from real2proc.geometry.vggt import VGGT

    return VGGT(CHECKPOINT)


def test_vggt_predict(vggt_model, tmp_path):
    """Smoke test on a few frames of a textured synthetic scene (camera panning)."""
    rng = np.random.default_rng(0)
    texture = (rng.uniform(0, 255, (60, 120, 3))).astype(np.uint8).repeat(8, 0).repeat(8, 1)
    images = [texture[40:520, 40 * i : 40 * i + 640].copy() for i in range(4)]
    geom, frames = vggt_model.predict([0, 1, 2, 3], images)

    h, w = geom.image_size
    assert w == 518 and frames.shape == (4, h, w, 3)
    assert geom.depth.shape == (4, h, w) and np.isfinite(geom.depth).all()
    assert (geom.depth > 0).all() and (geom.depth_conf >= 1).all()
    identity = np.hstack([np.eye(3), np.zeros((3, 1))])
    np.testing.assert_allclose(geom.extrinsics[0], identity, atol=1e-4)
    R = geom.extrinsics[:, :, :3]
    np.testing.assert_allclose(R @ R.transpose(0, 2, 1), np.tile(np.eye(3), (4, 1, 1)), atol=1e-3)
    principal = np.tile([w / 2, h / 2], (4, 1))
    np.testing.assert_allclose(geom.intrinsics[:, :2, 2], principal, atol=1e-3)

    geom.save(tmp_path / "geometry.npz")
    Geometry.load(tmp_path / "geometry.npz")
