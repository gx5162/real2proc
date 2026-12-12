import json

import numpy as np
import pytest

from real2proc.eval.arkitscenes import (
    Box,
    EvalConfig,
    GroundTruth,
    align,
    annotation_boxes,
    box_from_corners,
    iou_3d,
    match,
    read_traj,
    rotate_upright,
    size_error,
    umeyama,
    yaw_error_deg,
)


def _yaw_axes(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def _box(center, size, yaw=0.0, label="cabinet"):
    return Box(label, np.asarray(center, float), np.asarray(size, float), _yaw_axes(yaw))


def test_rotate_upright_turns_the_sky_to_the_top():
    img = np.zeros((2, 3), int)
    img[:, 0] = 1  # sky on the left
    up = rotate_upright(img, "Left")
    assert up.shape == (3, 2) and (up[0] == 1).all()
    img = np.zeros((2, 3), int)
    img[:, -1] = 1  # sky on the right
    assert (rotate_upright(img, "Right")[0] == 1).all()
    assert (rotate_upright(np.array([[0], [1]]), "Down") == [[1], [0]]).all()
    with pytest.raises(ValueError):
        rotate_upright(img, "left")


def test_iou_of_upright_boxes():
    a = _box([0, 0, 0], [2, 2, 2])
    assert iou_3d(a.corners(), a.corners()) == pytest.approx(1)
    b = _box([1, 0, 0], [2, 2, 2])  # half overlap: 4 / (8 + 8 - 4)
    assert iou_3d(a.corners(), b.corners()) == pytest.approx(1 / 3)
    c = _box([0, 0, 1], [2, 2, 2])  # same, shifted up
    assert iou_3d(a.corners(), c.corners()) == pytest.approx(1 / 3)
    r = _box([0, 0, 0], [2, 2, 2], yaw=45)  # octagon: 8(sqrt2 - 1) area
    inter = 8 * (np.sqrt(2) - 1) * 2
    assert iou_3d(a.corners(), r.corners()) == pytest.approx(inter / (16 - inter))
    assert iou_3d(a.corners(), _box([5, 0, 0], [2, 2, 2]).corners()) == 0


def test_box_from_corners_recovers_the_box():
    b = _box([1, 2, 0.5], [3, 1, 1], yaw=30)
    r = box_from_corners("x", b.corners())
    assert np.allclose(r.center, b.center)
    assert np.allclose(sorted(r.size[:2]), [1, 3]) and r.size[2] == pytest.approx(1)
    assert yaw_error_deg(r, b) == pytest.approx(0, abs=1e-6)
    assert size_error(r, b) == pytest.approx(0, abs=1e-9)


def test_yaw_error_is_modulo_90():
    a = _box([0, 0, 0], [1, 2, 1], yaw=0)
    assert yaw_error_deg(a, _box([0, 0, 0], [1, 2, 1], yaw=90)) == pytest.approx(0, abs=1e-9)
    assert yaw_error_deg(a, _box([0, 0, 0], [1, 2, 1], yaw=100)) == pytest.approx(10)
    assert yaw_error_deg(a, _box([0, 0, 0], [1, 2, 1], yaw=-30)) == pytest.approx(30)


def test_matching_is_one_to_one_and_respects_classes():
    cfg = EvalConfig(classes={"chair": ["chair", "armchair"], "sofa": ["sofa", "armchair"]})
    gts = [_box([0, 0, 0], [1, 1, 1], label="chair"), _box([3, 0, 0], [2, 1, 1], label="sofa")]
    preds = [
        _box([0.1, 0, 0], [1, 1, 1], label="armchair"),  # good chair
        _box([0, 0, 0], [1, 1, 1], label="chair"),  # better chair: takes it
        _box([3, 0, 0], [2, 1, 1], label="chair"),  # right place, but a chair is no sofa
    ]
    m = match(preds, gts, cfg.allowed, 0.25)
    assert [(i, j) for i, j, _ in m] == [(1, 0)]


def test_umeyama_recovers_a_similarity():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(30, 3))
    a = np.radians(40)
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    dst = 1.7 * src @ R.T + [1, 2, 3]
    s, R2, t = umeyama(src, dst)
    assert s == pytest.approx(1.7) and np.allclose(R2, R) and np.allclose(t, [1, 2, 3])
    assert umeyama(src, dst, with_scale=False)[0] == 1.0


def test_align_finds_the_time_offset_and_scale(tmp_path):
    times = np.arange(0, 20, 0.1)
    path = np.stack(
        [np.cos(times / 3) * 3, np.sin(times / 2) * 2, 0.1 * times], 1
    )  # world-space centres
    lines = [
        f"{100 + t:.3f} 0 0 0 {-c[0]} {-c[1]} {-c[2]}" for t, c in zip(times, path, strict=True)
    ]
    (tmp_path / "traj.txt").write_text("\n".join(lines) + "\n")
    t_traj, centres = read_traj(tmp_path / "traj.txt")
    assert np.allclose(centres, path)  # identity rotation: centre = -t
    gt = GroundTruth("v", 30.0, 100.0, [], t_traj, centres)
    key_t = np.linspace(1, 18, 40)
    true_offset = 0.4
    ours = (
        np.stack([np.interp(key_t + true_offset, times, path[:, k]) for k in range(3)], 1) / 2.0
    )  # half scale
    res = align(ours, key_t, gt, np.round(np.arange(-1, 1.01, 0.05), 3))
    assert res.time_offset == pytest.approx(true_offset)
    assert res.scale == pytest.approx(2.0, rel=1e-3) and res.rmse < 1e-3 and res.tilt_deg < 0.1


def test_annotation_boxes_reads_obb_aligned(tmp_path):
    ann = {"data": [{"label": "sofa", "uid": "u1", "segments": {"obbAligned": {
        "centroid": [1, 2, 3], "axesLengths": [2, 1, 0.8],
        "normalizedAxes": [0, 1, 0, -1, 0, 0, 0, 0, 1]}}}]}  # fmt: skip
    p = tmp_path / "a.json"
    p.write_text(json.dumps(ann))
    (b,) = annotation_boxes(p)
    c = b.corners()
    # first axis is world y (length 2), second world -x (length 1)
    assert np.allclose(c.min(0), [0.5, 1, 2.6]) and np.allclose(c.max(0), [1.5, 3, 3.4])
