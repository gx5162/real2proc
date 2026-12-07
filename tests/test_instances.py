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
    Config(**cfg["aggregate"])  # every key is a Config field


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


def test_aggregate_merge_vote_and_filter():
    cab = _box_mask(5, 20, 5, 20)
    cab_shifted = _box_mask(6, 20, 5, 21)  # same object, found by a second prompt
    fridge = _box_mask(5, 35, 35, 50)
    shelf = _box_mask(25, 38, 2, 30)
    spec = {
        1: ("cabinet", cab, 0.9, ALL),
        2: ("cupboard", cab_shifted, 0.6, ALL),
        3: ("fridge", fridge, 0.8, ALL),
        4: ("bookshelf", fridge, 0.3, ALL[:6]),  # look-alike vote on the fridge, outvoted
        5: ("bookshelf", shelf, 0.9, ALL),  # a decoy on its own: dropped
        6: ("lamp", _box_mask(30, 35, 52, 58), 0.9, [10, 20]),  # too few frames: dropped
    }
    res = _run(spec)
    objs = res.instances.objects
    assert [o.generator for o in objs] == ["refrigerator", "cabinet"]  # sorted by vote weight
    fr, ca = objs
    assert ca.prompts == ["cabinet", "cupboard"] and ca.confidence == 1.0
    assert set(fr.votes) == {"refrigerator", IGNORE} and 0.5 < fr.confidence < 1.0
    assert fr.num_frames == len(ALL) and ca.max_score == 0.9
    assert [k.frame_id for k in ca.keyframes] == KEYFRAMES
    # merged mask is the union of both tracks
    assert res.instances.mask(1, 10).sum() == (cab | cab_shifted).sum()
    assert res.instances.masks.shape == (2, len(KEYFRAMES), H, W)


def test_aggregate_drops_doors_inside_cabinets(tmp_path):
    """A cabinet's door, found as "door", is dropped (and listed); a room door beside
    the cabinet and a box inside the cabinet's outline (not a part) are kept."""
    vocab = Vocabulary.from_config({"prompts": {"cabinet": ["cabinet"], "door": ["door"],
                                                "box": ["cardboard box"]}})  # fmt: skip
    cab = _box_mask(5, 35, 5, 30)
    spec = {
        1: ("cabinet", cab, 0.9, ALL),
        2: ("door", _box_mask(8, 32, 7, 17), 0.8, ALL),  # the cabinet's left door
        3: ("door", _box_mask(2, 38, 40, 52), 0.8, ALL),  # a room door next to it
        4: ("cardboard box", _box_mask(10, 15, 20, 26), 0.9, ALL),  # on a shelf in it
    }
    images = np.full((len(KEYFRAMES), H, W, 3), 128, np.uint8)
    source = {f: np.full((H, W, 3), 200, np.uint8) for f in KEYFRAMES}
    res = aggregate(_tracks(spec), _geometry(), vocab, lambda m: m, images, source, Config())
    gens = [o.generator for o in res.instances.objects]
    assert sorted(gens) == ["box", "cabinet", "door"]
    (d,) = res.instances.dropped
    assert d["generator"] == "door" and d["inside"] == "cabinet" and d["frames_inside"] == 1.0
    assert gens[d["inside_id"]] == "cabinet"
    res.instances.save(tmp_path)
    assert Instances.load(tmp_path).dropped == res.instances.dropped
    # the rule off: both doors stay
    res = aggregate(_tracks(spec), _geometry(), vocab, lambda m: m, images, source,
                    Config(embedded={}))  # fmt: skip
    assert [o.generator for o in res.instances.objects].count("door") == 2


def test_aggregate_no_merge_below_iou():
    a, b = _box_mask(5, 20, 5, 20), _box_mask(5, 20, 15, 30)  # IoU 0.2
    res = _run({1: ("cabinet", a, 0.9, ALL), 2: ("cabinet", b, 0.8, ALL)})
    assert len(res.instances.objects) == 2


def test_aggregate_points():
    res = _run({1: ("cabinet", _box_mask(5, 25, 10, 40), 0.9, ALL)}, conf_keep=1.0, erode_px=2)
    (obj,) = res.instances.objects
    pts, cols = res.points[0]
    assert obj.num_points == len(pts) > 0 and cols.shape == pts.shape
    assert obj.points == "points/0.ply"
    # depth 2 in front of every camera, which all look down +z
    assert abs(obj.centroid[2] - 2.0) < 0.05
    # eroded: back-projected points lie inside the (un-eroded) box rays of camera 0
    x = pts[:, 0] / pts[:, 2] * 50 + W / 2
    assert x.min() > 10 and x.max() < 40 + 0.05 * 3 * 50 / 2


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


def test_prune_session_keeps_what_tracking_reads():
    """Stored SAM 3 outputs: the mask memory of the newest `recent` ordinary frames and
    the newest `cond` conditioning frames stays, high_res_masks only on the newest
    frame, pointers everywhere; kept slices of a batch get their own storage."""
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from real2proc.instances.sam3 import prune_session

    batch = torch.zeros(1, 2, 4)  # one frame's memory over 2 objects

    def out(f):
        return {"maskmem_features": batch[:, :1].clone() if f != 6 else batch[:, :1],
                "maskmem_pos_enc": torch.zeros(4), "pred_masks": torch.zeros(4),
                "high_res_masks": torch.zeros(16), "object_pointer": torch.zeros(2)}  # fmt: skip

    cond_frames, frames = [0, 3, 6], [1, 2, 4, 5, 7, 8, 9]
    obj = {"cond_frame_outputs": {f: out(f) for f in cond_frames},
           "non_cond_frame_outputs": {f: out(f) for f in frames}}  # fmt: skip
    session = SimpleNamespace(output_dict_per_obj={0: obj})
    prune_session(session, recent=3, cond=2)

    def heavy(storage):
        return sorted(f for f, o in obj[storage].items() if "maskmem_features" in o)

    assert heavy("cond_frame_outputs") == [3, 6]
    assert heavy("non_cond_frame_outputs") == [7, 8, 9]
    assert all("object_pointer" in o for outs in obj.values() for o in outs.values())
    assert [f for outs in obj.values() for f, o in outs.items() if "high_res_masks" in o] == [9]
    kept = obj["cond_frame_outputs"][6]["maskmem_features"]
    assert kept.untyped_storage().nbytes() == kept.numel() * kept.element_size()
    assert prune_session(session, recent=3, cond=2) == 0  # nothing left to drop


def test_sam3_smoke():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pathlib import Path

    model = Path(__file__).resolve().parents[1] / "data/checkpoints/sam3"
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    if not (model / "config.json").is_file():
        pytest.skip(f"no SAM 3 checkpoint in {model}")
    from real2proc.instances.sam3 import Sam3Tracker

    frames = [np.full((240, 320, 3), 128, np.uint8) for _ in range(3)]
    frames[1][80:160, 100:220] = (150, 90, 40)  # a brown block
    tracks = Sam3Tracker(str(model)).track(
        frames, [0, 2, 4], ["cabinet"], keep_masks_for=[2], progress=False
    )
    assert tracks.frame_ids == [0, 2, 4] and tracks.source_size == (240, 320)
    for d in tracks.detections:
        assert tracks.prompt[d.track] == "cabinet" and 0 < d.area <= 1
