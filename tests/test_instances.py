"""Stage B (instances): format, vocabulary, aggregation on hand-made SAM 3 tracks.

The SAM 3 smoke test skips without transformers, a GPU, or the checkpoint in
data/checkpoints/sam3.
"""

import numpy as np
import pytest

from real2proc.instances.aggregate import Config, Detection, Tracks, aggregate, write_result
from real2proc.instances.vocabulary import IGNORE, Vocabulary
from real2proc.io.geometry import Geometry
from real2proc.io.instances import Instances, KeyframeView, ObjectInstance

H, W = 40, 60
KEYFRAMES = [0, 10, 20, 30]

# --- vocabulary ---------------------------------------------------------------------------


def test_vocabulary():
    v = Vocabulary.from_config(
        {
            "prompts": {"cabinet": ["Cabinet", "cupboard"], "refrigerator": ["fridge"]},
            "ignore": ["bed"],
        }
    )
    assert v.prompts == ["cabinet", "cupboard", "fridge", "bed"]
    assert v.generator("CABINET ") == "cabinet" and v.generator("bed") == IGNORE
    assert v.generators == ["cabinet", "refrigerator"]


@pytest.mark.parametrize(
    ("cfg", "match"),
    [
        ({"prompts": {"spaceship": ["spaceship"]}}, "unknown generators"),
        ({"prompts": {"cabinet": ["box"], "box": ["box"]}}, "listed twice"),
        ({"prompts": {"cabinet": ["cabinet"]}, "ignore": ["Cabinet"]}, "listed twice"),
        ({"prompts": {}, "ignore": ["bed"]}, "no prompts"),
        ({"prompts": {"cabinet": [" "]}}, "empty prompt"),
    ],
)
def test_vocabulary_errors(cfg, match):
    with pytest.raises(ValueError, match=match):
        Vocabulary.from_config(cfg)


def test_default_config_is_valid():
    from pathlib import Path

    import yaml

    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs/instances.yaml").read_text())
    v = Vocabulary.from_config(cfg)
    assert "cabinet" in v.generators and IGNORE in v.to_generator.values()
    agg = Config(**cfg["aggregate"])  # every key is a Config field
    from real2proc.instances.lift import LiftConfig
    from real2proc.instances.maskgraph import GraphConfig

    GraphConfig.from_dict(agg.graph)
    LiftConfig.from_dict(agg.lift)


# --- instances format ---------------------------------------------------------------------


def _instances(n_obj=2):
    masks = np.zeros((n_obj, len(KEYFRAMES), H, W), bool)
    masks[:, 1, 5:15, 10:30] = True
    objs = [
        ObjectInstance(
            id=i,
            generator="cabinet",
            confidence=0.9,
            votes={"cabinet": 1.0},
            prompts=["cabinet"],
            num_frames=12,
            max_score=0.8,
            keyframes=[KeyframeView(10, 0.8, [10, 5, 30, 15], 0.08)],
        )
        for i in range(n_obj)
    ]
    return Instances(KEYFRAMES, (H, W), (H * 2, W * 2), objs, masks)


def test_instances_roundtrip(tmp_path):
    inst = _instances()
    inst.save(tmp_path)
    back = Instances.load(tmp_path)
    np.testing.assert_array_equal(back.masks, inst.masks)
    assert back.objects == inst.objects and back.source_size == (H * 2, W * 2)
    assert back.mask(1, 10).sum() == 200


def test_instances_roundtrip_empty(tmp_path):
    inst = Instances(KEYFRAMES, (H, W), (H, W), [], np.zeros((0,)))
    inst.save(tmp_path)
    assert Instances.load(tmp_path).masks.shape == (0, len(KEYFRAMES), H, W)


def test_instances_validation():
    inst = _instances()
    with pytest.raises(ValueError, match="masks"):
        Instances(KEYFRAMES, (H, W), (H, W), inst.objects, inst.masks[:, :, :-1])
    inst.objects[1].id = 5
    with pytest.raises(ValueError, match="object ids"):
        Instances(KEYFRAMES, (H, W), (H, W), inst.objects, inst.masks)
    inst.objects[1].id = 1
    inst.objects[1].keyframes[0].frame_id = 11
    with pytest.raises(ValueError, match="not in frame_ids"):
        Instances(KEYFRAMES, (H, W), (H, W), inst.objects, inst.masks)


# --- aggregation --------------------------------------------------------------------------


def _geometry():
    f = 50.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    ext = [np.hstack([np.eye(3), [[-0.05 * i], [0], [0]]]) for i in range(len(KEYFRAMES))]
    rng = np.random.default_rng(0)
    return Geometry(
        frame_ids=KEYFRAMES,
        image_size=(H, W),
        intrinsics=np.stack([K] * len(KEYFRAMES)),
        extrinsics=np.stack(ext),
        depth=np.full((len(KEYFRAMES), H, W), 2.0) + rng.normal(0, 0.01, (len(KEYFRAMES), H, W)),
        depth_conf=rng.uniform(1, 5, (len(KEYFRAMES), H, W)),
    )


def _box_mask(y0, y1, x0, x1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


def _tracks(spec):
    """spec: track -> (prompt, mask, score, frame ids). Every 2nd frame is processed."""
    frames = list(range(0, 31, 2))
    t = Tracks(frame_ids=frames, source_size=(H, W))
    for tid, (prompt, mask, score, fids) in spec.items():
        t.prompt[tid] = prompt
        for fid in fids:
            t.detections.append(Detection(tid, fid, score, float(mask.mean()), [0, 0, 1, 1]))
            if fid in KEYFRAMES:
                t.masks.setdefault(fid, {})[tid] = mask
    return t


VOCAB = Vocabulary.from_config(
    {
        "prompts": {
            "cabinet": ["cabinet", "cupboard"],
            "refrigerator": ["fridge"],
            "lamp": ["lamp"],
        },
        "ignore": ["bookshelf"],
    }
)
ALL = list(range(0, 31, 2))


def _run(spec, **cfg):
    images = np.full((len(KEYFRAMES), H, W, 3), 128, np.uint8)
    source = {f: np.full((H, W, 3), 200, np.uint8) for f in KEYFRAMES}
    return aggregate(_tracks(spec), _geometry(), VOCAB, lambda m: m, images, source, Config(**cfg))


def test_aggregate_points():
    res = _run({1: ("cabinet", _box_mask(5, 25, 10, 40), 0.9, ALL)}, conf_keep=1.0)
    (obj,) = res.instances.objects
    pts, cols = res.points[0]
    assert obj.num_points == len(pts) > 0 and cols.shape == pts.shape
    assert obj.points == "points/0.ply"
    # depth 2 in front of every camera, which all look down +z
    assert abs(obj.centroid[2] - 2.0) < 0.05
    # the points lie inside the box rays of camera 0 (give or take the cameras' 5 cm steps)
    x = pts[:, 0] / pts[:, 2] * 50 + W / 2
    assert x.min() > 10 - 4 and x.max() < 40 + 4


def test_aggregate_crops():
    mask = _box_mask(0, 20, 0, 20)  # touches the image corner
    res = _run({1: ("cabinet", mask, 0.9, ALL)}, crop_min_angle=0.0, num_crops=3, crop_size=32)
    (obj,) = res.instances.objects
    assert len(obj.crops) == 3 == len(res.crops[0])
    _, rgba = res.crops[0][0]
    assert rgba.shape == (32, 32, 4)
    assert rgba[..., 3].max() == 255 and rgba[..., 3].min() == 0  # padding is transparent


def test_crop_angle_diversity():
    # cameras move 5 cm at 2 m: views differ by < 15 degrees, so only one crop
    res = _run({1: ("cabinet", _box_mask(5, 20, 5, 20), 0.9, ALL)}, crop_min_angle=15.0)
    assert len(res.instances.objects[0].crops) == 1


def test_write_result(tmp_path):
    res = _run({1: ("cabinet", _box_mask(5, 20, 5, 20), 0.9, ALL)}, crop_min_angle=0.0)
    write_result(tmp_path, res)
    back = Instances.load(tmp_path)
    obj = back.objects[0]
    assert (tmp_path / obj.points).is_file()
    assert all((tmp_path / c).is_file() for c in obj.crops)


def test_mask_to_model():
    from real2proc.geometry.vggt import input_shape, mask_to_model

    m = np.zeros((1280, 720), bool)
    m[540:740, 260:460] = True  # center of a portrait frame
    out = mask_to_model(m)
    assert out.shape == input_shape(1280, 720)[1:] == (518, 518)
    scale = 518 / 720
    assert abs(out.sum() - m.sum() * scale**2) / (m.sum() * scale**2) < 0.05


# --- SAM 3 --------------------------------------------------------------------------------


def test_sam3_detector_smoke():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pathlib import Path

    model = Path(__file__).resolve().parents[1] / "data/checkpoints/sam3"
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    if not (model / "config.json").is_file():
        pytest.skip(f"no SAM 3 checkpoint in {model}")
    from real2proc.instances.sam3 import Sam3Detector

    frames = [np.full((240, 320, 3), 128, np.uint8) for _ in range(2)]
    frames[1][80:160, 100:220] = (150, 90, 40)  # a brown block
    tracks = Sam3Detector(str(model)).detect(frames, [0, 2], ["cabinet", "box"], progress=False)
    assert tracks.frame_ids == [0, 2] and tracks.source_size == (240, 320)
    for d in tracks.detections:  # every detection is its own track, with its own mask
        assert tracks.prompt[d.track] in ("cabinet", "box") and 0 < d.area <= 1
        assert d.track in tracks.masks[d.frame_id]
    assert len({d.track for d in tracks.detections}) == len(tracks.detections)


# --- mask graph (instances/maskgraph.py) ------------------------------------------------------


def _graph(spec, vocab=VOCAB, **graph):
    images = np.full((len(KEYFRAMES), H, W, 3), 128, np.uint8)
    source = {f: np.full((H, W, 3), 200, np.uint8) for f in KEYFRAMES}
    cfg = Config(graph=graph)
    return aggregate(_tracks(spec), _geometry(), vocab, lambda m: m, images, source, cfg)


def test_graph_one_object_per_thing():
    """Duplicates from two prompts merge; separate objects stay apart; a look-alike
    alone and a speck are dropped; every track says where its masks went."""
    cab = _box_mask(5, 20, 5, 20)
    spec = {
        1: ("cabinet", cab, 0.9, ALL),
        2: ("cupboard", _box_mask(6, 20, 5, 21), 0.6, ALL),
        3: ("fridge", _box_mask(5, 35, 35, 50), 0.8, ALL),
        5: ("bookshelf", _box_mask(25, 38, 2, 30), 0.9, ALL),
        6: ("lamp", _box_mask(30, 32, 55, 57), 0.9, ALL),  # 2 px: ~4 cm at 2 m
    }
    res = _graph(spec)
    objs = res.instances.objects
    assert sorted(o.generator for o in objs) == ["cabinet", "refrigerator"]
    ca = next(o for o in objs if o.generator == "cabinet")
    assert ca.prompts == ["cabinet", "cupboard"]
    fate = {t["track"]: t["object"] for t in res.instances.tracks}
    assert fate[1] == fate[2] == ca.id and fate[3] != ca.id
    assert fate[5] == "ignored look-alike" and not isinstance(fate[6], int)
    assert res.stats["seen_in_own_keyframe"] == 1.0
    # smaller than min_extent x the median depth (2 m) across: a speck
    res = _graph({1: spec[1]}, min_extent=0.3)  # 0.6 m; the cabinet is ~0.4 m
    assert res.instances.objects == []
    assert res.instances.tracks[0]["object"].startswith("a speck")


def test_graph_glimpse_and_parts_join_their_object():
    """A glimpse of part of an object, seen only when the whole is not (another
    track), joins it: the views of the whole see the glimpse inside its mask. A door
    always inside its cabinet's mask joins the cabinet. Two objects side by side, each
    with its own mask in every view, stay two."""
    vocab = Vocabulary.from_config({"prompts": {"cabinet": ["cabinet"], "door": ["door"],
                                                "lamp": ["lamp"]}})  # fmt: skip
    cab = _box_mask(5, 30, 5, 25)
    spec = {
        1: ("cabinet", cab, 0.9, [0, 2, 4, 10, 12]),  # keyframes 0, 10
        2: ("cabinet", _box_mask(8, 20, 8, 20), 0.8, [20, 22, 30]),  # keyframes 20, 30
        3: ("door", _box_mask(10, 25, 10, 20), 0.9, ALL),  # inside the cabinet
        4: ("cabinet", _box_mask(5, 30, 30, 50), 0.9, ALL),  # a second cabinet beside it
    }
    res = _graph(spec, vocab)
    objs = res.instances.objects
    fate = {t["track"]: t["object"] for t in res.instances.tracks}
    assert fate[1] == fate[2] == fate[3] != fate[4]
    assert sorted(o.generator for o in objs) == ["cabinet", "cabinet"]
    # off: no two masks agree enough, so every mask is alone (one keyframe: dropped)
    res = _graph(spec, vocab, consensus=1.01)
    assert res.instances.objects == []


def test_graph_mask_of_two_objects_does_not_join_them():
    """A mask that covers two cabinets in one keyframe (each has its own mask in the
    others) is set aside, so the two stay apart; a box always inside the dresser's
    mask, with its own mask too, stays a box."""
    vocab = Vocabulary.from_config({"prompts": {"cabinet": ["cabinet"], "box": ["box"]}})
    left, right = _box_mask(5, 30, 5, 25), _box_mask(5, 30, 30, 50)
    spec = {
        1: ("cabinet", left, 0.9, ALL),
        2: ("cabinet", right, 0.9, ALL),
        3: ("cabinet", left | right | _box_mask(5, 30, 25, 30), 0.7, [0, 2]),  # keyframe 0
        4: ("box", _box_mask(8, 14, 34, 42), 0.9, ALL),  # on/in front of the right one
    }
    res = _graph(spec, vocab)
    fate = {t["track"]: t["object"] for t in res.instances.tracks}
    assert len({fate[1], fate[2], fate[4]}) == 3
    assert fate[3] == "mask of several objects"
    assert res.stats["masks_of_several_objects"] == 1


# --- voxel ownership (instances/lift.py) ------------------------------------------------------


def _detections(spec):
    """spec: [(keyframe id, prompt, mask, score)]: one detection each, no tracking (as
    Sam3Detector gives them)."""
    t = Tracks(frame_ids=KEYFRAMES, source_size=(H, W))
    for i, (fid, prompt, mask, score) in enumerate(spec):
        t.prompt[i] = prompt
        t.detections.append(Detection(i, fid, score, float(mask.mean()), [0, 0, 1, 1]))
        t.masks.setdefault(fid, {})[i] = mask
    return t


def _lift(spec, vocab=VOCAB, **lift):
    images = np.full((len(KEYFRAMES), H, W, 3), 128, np.uint8)
    source = {f: np.full((H, W, 3), 200, np.uint8) for f in KEYFRAMES}
    cfg = Config(lift=lift)
    return aggregate(_detections(spec), _geometry(), vocab, lambda m: m, images, source, cfg)


def _pixels(points):
    """Keyframe 0 pixels (u, v) of world points (keyframe 0's camera is the world)."""
    f = 50.0
    return (np.rint(f * points[:, 0] / points[:, 2] + W / 2).astype(int),
            np.rint(f * points[:, 1] / points[:, 2] + H / 2).astype(int))  # fmt: skip


def test_lift_objects_own_their_points():
    """Per-keyframe detections become one object per thing (a duplicate from a second
    prompt joins it); each scene point belongs to one object at most, a lamp in front
    of a cabinet keeps its own points, and crops come from the object's keyframes."""
    vocab = Vocabulary.from_config({"prompts": {"cabinet": ["cabinet", "cupboard"],
                                                "refrigerator": ["fridge"], "lamp": ["lamp"]}})  # fmt: skip
    cab, lamp, fridge = _box_mask(5, 30, 5, 25), _box_mask(10, 20, 10, 20), _box_mask(5, 35, 35, 50)
    # the masks move with the camera (0.05 m per keyframe at 2 m: 1.25 px)
    spec = [(f, prompt, np.roll(mask, -round(1.25 * i), axis=1), score)
            for i, f in enumerate(KEYFRAMES) for prompt, mask, score in
            [("cabinet", cab, 0.9), ("cupboard", cab, 0.6), ("lamp", lamp, 0.8),
             ("fridge", fridge, 0.8)]]  # fmt: skip
    res = _lift(spec, vocab)
    objs = {o.generator: o for o in res.instances.objects}
    assert sorted(objs) == ["cabinet", "lamp", "refrigerator"]
    assert objs["cabinet"].prompts == ["cabinet", "cupboard"]
    region = {"cabinet": cab & ~lamp, "lamp": lamp, "refrigerator": fridge}
    seen = set()
    for gen, o in objs.items():
        pts, _ = res.points[o.id]
        u, v = _pixels(pts.astype(np.float64))
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        assert ok.all() and region[gen][v, u].mean() > 0.9, gen
        keys = {tuple(p) for p in np.round(pts, 5)}
        assert not keys & seen  # no point in two objects
        seen |= keys
        assert res.crops[o.id] and all(fid in KEYFRAMES for fid, _ in res.crops[o.id])
    assert res.stats["voxels_owned"] <= res.stats["voxels"]


def test_lift_drops_objects_left_without_points():
    spec = [(f, "cabinet", _box_mask(5, 30, 5, 25), 0.9) for f in KEYFRAMES]
    res = _lift(spec, min_voxels=10**6)
    assert res.instances.objects == []
    assert res.instances.dropped[0]["why"].startswith("its points belong to other objects")


def test_lift_settings_are_checked():
    with pytest.raises(ValueError, match="unknown lift settings"):
        _lift([(0, "cabinet", _box_mask(5, 30, 5, 25), 0.9)], voxels=0.1)


# --- whole-object crops (instances/complete.py) -------------------------------------------


def test_source_intrinsics_undo_the_resize_and_crop():
    from real2proc.instances.complete import source_intrinsics

    K = np.array([[400.0, 0, 259], [0, 400, 147], [0, 0, 1]])
    assert np.allclose(source_intrinsics(K, (294, 518)), K)  # the model's own size
    Ks = source_intrinsics(K, (720, 1280))  # 1280x720 -> 518x291 (+ padding to 294)
    assert np.isclose(Ks[0, 0], 400 * 1280 / 518) and np.isclose(Ks[0, 2], 1280 / 2, atol=2)


def test_complete_view_paints_hidden_and_cut_off_parts():
    """A wall-like object at 2 m, its left part hidden behind something at 1 m and its
    right end past the image edge: the photo stays where it is seen, the rest is painted
    from its points; the thing in front is not painted over where the object is seen."""
    from real2proc.instances.complete import complete_view

    h, w = 294, 518
    K = np.array([[300.0, 0, w / 2], [0, 300, h / 2], [0, 0, 1]])
    E = np.hstack([np.eye(3), np.zeros((3, 1))])
    # the object: x in [-1, 2.5] m (past the right edge at x = 1.73), y in [-0.4, 0.4]
    xs, ys = np.meshgrid(np.arange(-1.0, 2.5, 0.01), np.arange(-0.4, 0.4, 0.01))
    pts = np.stack([xs.ravel(), ys.ravel(), np.full(xs.size, 2.0)], 1)
    cols = np.full((len(pts), 3), (200, 100, 50), np.uint8)
    depth = np.full((h, w), 4.0)
    u = (K[0, 0] * pts[:, 0] / 2 + K[0, 2]).round().astype(int)
    v = (K[1, 1] * pts[:, 1] / 2 + K[1, 2]).round().astype(int)
    ok = (u >= 0) & (u < w)
    depth[v[ok], u[ok]] = 2.0
    occ = np.zeros((h, w), bool)
    occ[:, 80:180] = True  # something at 1 m in front of the object's left part
    depth[occ] = 1.0
    frame = np.full((h, w, 3), 30, np.uint8)
    frame[depth == 2.0] = (210, 110, 60)
    mask = depth == 2.0  # SAM 3 sees the object where it is not hidden
    canvas, alpha, filled, (ox, oy) = complete_view(frame, mask, pts, cols, depth, K, E)
    assert ox == 0 and canvas.shape[1] > w  # the canvas reaches past the right edge
    rows = slice(oy + 130, oy + 160)
    assert alpha[rows, ox + 115 : ox + 175].all() and filled[rows, ox + 115 : ox + 175].all()
    assert alpha[rows, ox + w + 10 : ox + w + 60].all()  # past the edge: painted
    assert not filled[mask.nonzero()[0] + oy, mask.nonzero()[1] + ox].any()  # photo kept
    assert not alpha[rows, ox + 5 : ox + 20].any()  # left of the object: nothing
    assert np.abs(canvas[oy + 145, ox + 120].astype(int) - (210, 110, 60)).max() < 20


def test_graph_joins_groups_never_seen_together_when_one_lies_inside_the_other():
    """Step 4b: two groups of one generator that no view could test join when one lies
    inside the other's convex hull (a sofa seen from the front and from the back); one
    beside it, one of another generator, or a pair views could judge, stay apart."""
    from real2proc.instances.maskgraph import GraphConfig, Node, _join_unseen

    rng = np.random.default_rng(0)

    def node(lo, hi):
        pts = rng.uniform(lo, hi, size=(200, 3))
        return Node(track=0, kf=0, mask=np.zeros((1, 1), bool), points=pts, score=1.0, area=0.1)

    nodes = [
        node([0, 0, 0], [2, 1, 1]),  # 0 sofa, front views
        node([0.5, 0.6, 0.2], [1.5, 0.9, 0.9]),  # 1 sofa, back views: inside 0
        node([2.1, 0, 0], [3, 1, 1]),  # 2 sofa beside it
        node([0.2, 0.2, 0.2], [0.8, 0.8, 0.8]),  # 3 chair inside 0's hull
        node([1.2, 0.1, 0.1], [1.8, 0.5, 0.5]),  # 4 sofa inside 0, but judged by views
    ]
    kind = ["sofa", "sofa", "sofa", "chair", "sofa"]
    pairs = {(0, 1), (0, 2), (0, 3), (0, 4)}
    tested = {(0, 4)}
    parent = list(range(len(nodes)))

    def find(a):
        while parent[a] != a:
            a = parent[a]
        return a

    joins = _join_unseen(nodes, kind, pairs, tested, set(), find, parent, GraphConfig())
    assert joins == 1
    assert find(0) == find(1)
    assert len({find(0), find(2), find(3), find(4)}) == 4
    # off
    parent[:] = range(len(nodes))
    cfg = GraphConfig(unseen_contained=2.0)  # never reached
    assert _join_unseen(nodes, kind, pairs, tested, set(), find, parent, cfg) == 0
