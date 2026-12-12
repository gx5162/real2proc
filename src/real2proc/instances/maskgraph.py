"""Objects from SAM 3's keyframe masks by multi-view consensus (numpy only).

One test decides which masks are one object, in the spirit of MaskClustering (Yan et
al., CVPR 2024): **two masks are the same object if the other views that see both of
them put them in one mask.** (A "track" here is one SAM 3 detection: its masks; with
per-keyframe detection, one mask.)

1. **Nodes.** Every SAM 3 mask in every keyframe, with its 3D points (its pixels'
   depth, the confident ones if there are enough, ``Geometry``'s world frame).
2. **Who sees what.** Each node's points are projected into every keyframe. A
   keyframe sees the node if at least ``visible`` of its points land in the image
   with depth agreeing to ``depth_tol`` (not hidden behind something nor out of view).
   A mask there holds the node if it covers at least ``contained`` of those points.
3. **Masks of several objects.** The same test checks each mask on its own: if, in
   most other views that see it, no mask holds its points but two or more share them,
   it covered several objects (a wardrobe and the dresser beside it). It is set aside:
   it neither joins objects nor counts as holding anything.
4. **Consensus.** In a view, a node's mask is the smallest one holding it (a box on a
   dresser is held by its own mask, not the dresser's). For two nodes whose points
   are near each other, the observers are the views that see both and have a mask on
   each (a view where SAM 3 found nothing there says nothing); the supporters, those
   where it is the same mask. They are one object if supporters / observers >=
   ``consensus`` (over at least ``min_observers`` views; ``consensus_same_kind`` when
   both masks are of one generator): a glimpse joins its object,
   a duplicate from a second prompt merges, views with separate masks keep two objects
   apart. Parts (``parts``: a cabinet's door found as "door") join their container
   when any mask holds both.
4b. **Never seen together.** Two groups of one generator that no view could test (no
   mask pair between them has ``min_observers`` views seeing both: a sofa seen from
   its front in some keyframes and its back in others) are one object when, in 3D,
   one lies inside the other: at least ``unseen_contained`` of its points inside the
   other's convex hull. Groups that views keep apart stay apart.
5. **Objects.** Connected groups of nodes. The type is voted over the group's masks
   (score x area), seen in at least ``min_views`` keyframes, and at least
   ``min_extent`` x the scene's median depth across (no specks).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, fields

import numpy as np

from real2proc.instances.vocabulary import IGNORE, Vocabulary
from real2proc.io.geometry import Geometry


@dataclass
class GraphConfig:
    # two masks are one object when this fraction of the views that see both put them
    # in one mask, over at least min_observers views; consensus_same_kind for two masks
    # of the same generator (SAM 3 masks a bed whole in some views, its frame and
    # mattress apart in others), consensus for different ones (a dresser beside a
    # wardrobe, masked as one unit in most views); None: consensus for both
    consensus: float = 0.9
    consensus_same_kind: float | None = None
    min_observers: int = 2
    # an object is seen in at least min_views keyframes, and is at least min_extent x the
    # scene's median depth across (5-95 percentile of its points; ~10 cm in a room)
    min_views: int = 2
    min_extent: float = 0.04
    # a view sees a mask's points when at least `visible` of them land in its image with
    # depth within depth_tol (relative) of its own; a mask there contains them when it
    # holds at least `contained` of those
    visible: float = 0.5
    depth_tol: float = 0.1
    contained: float = 0.8
    # 3D points per mask; masks are compared when their points share a cell of
    # pair_voxel x the median depth
    max_points: int = 300
    pair_voxel: float = 0.1
    # two groups of one generator that no view could test are one object when at least
    # this share of one's points lies inside the other's convex hull; None: never
    unseen_contained: float | None = 0.5
    # part generator -> containers it is part of: such a pair is one object when any
    # mask holds both (SAM 3 masks a cabinet's door on its own as well)
    parts: dict = field(default_factory=lambda: {"door": [
        "cabinet", "drawer", "refrigerator", "dishwasher", "oven", "microwave"]})  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> GraphConfig:
        names = {f.name for f in fields(cls)}
        unknown = set(d) - names
        if unknown:
            raise ValueError(f"unknown mask graph settings: {sorted(unknown)}")
        return cls(**d)


@dataclass
class Node:
    track: int
    kf: int  # keyframe index
    mask: np.ndarray  # keyframe-size bool
    points: np.ndarray  # (P, 3) world
    score: float
    area: float  # source-frame mask area / image area (as SAM 3 reported it)


def _nodes(kf_masks, dets_by_track, kf_ids, geom, conf, cfg, rng) -> list[Node]:
    valid = np.isfinite(geom.depth) & (geom.depth > 0)
    from real2proc.geometry.unproject import unproject_depth

    world = unproject_depth(geom.depth, geom.intrinsics, geom.extrinsics)
    nodes = []
    for t in sorted(kf_masks):
        det = {d.frame_id: d for d in dets_by_track.get(t, [])}
        for i, m in sorted(kf_masks[t].items()):
            pts = world[i][m & conf[i]]
            if len(pts) < 50:
                pts = world[i][m & valid[i]]
            if len(pts) > cfg.max_points:
                pts = pts[rng.choice(len(pts), cfg.max_points, replace=False)]
            d = det.get(kf_ids[i])
            nodes.append(Node(t, i, m, pts.astype(np.float64), d.score if d else 0.0,
                              d.area if d else float(m.mean())))  # fmt: skip
    return nodes


def _views(nodes: list[Node], geom: Geometry, cfg: GraphConfig):
    """Per node and keyframe that sees it: the share of its visible points each mask
    of that keyframe covers. -> (seen (N, K) bool, shares: N dicts keyframe -> (M_k,)
    array, and per keyframe its node indices, in the order of the shares)."""
    k_n = geom.num_frames
    h, w = geom.image_size
    in_frame: list[list[int]] = [[] for _ in range(k_n)]
    for n, nd in enumerate(nodes):
        in_frame[nd.kf].append(n)
    stacks = [np.stack([nodes[n].mask for n in idx]) if idx else np.zeros((0, h, w), bool)
              for idx in in_frame]  # fmt: skip
    R = geom.extrinsics[:, :, :3].astype(np.float64)
    t = geom.extrinsics[:, :, 3].astype(np.float64)
    K = geom.intrinsics.astype(np.float64)
    depth = geom.depth
    seen = np.zeros((len(nodes), k_n), bool)
    shares: list[dict[int, np.ndarray]] = [{} for _ in nodes]
    for n, nd in enumerate(nodes):
        p = nd.points
        if len(p) == 0:
            continue
        cam = np.einsum("kij,pj->kpi", R, p) + t[:, None, :]  # (K, P, 3)
        z = cam[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = np.einsum("kij,kpj->kpi", K, cam)
            u = np.rint(uv[..., 0] / z)
            v = np.rint(uv[..., 1] / z)
        inside = (z > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ui = np.where(inside, u, 0).astype(np.int64)
        vi = np.where(inside, v, 0).astype(np.int64)
        d = depth[np.arange(k_n)[:, None], vi, ui]
        ok = inside & np.isfinite(d) & (d > 0) & (np.abs(z - d) <= cfg.depth_tol * d)
        for k in np.flatnonzero(ok.mean(axis=1) >= cfg.visible):
            sel = ok[k]
            seen[n, k] = True
            shares[n][k] = stacks[k][:, vi[k, sel], ui[k, sel]].mean(axis=1)
    return seen, shares, in_frame


def _several_objects(nodes, shares, in_frame, cfg: GraphConfig) -> set[int]:
    """Nodes whose mask covered several objects: in more of the other views that see
    it, two or more masks share its points with none holding them, than one holds it."""
    out = set()
    for n, nd in enumerate(nodes):
        whole = split = 0
        for k, sh in shares[n].items():
            if k == nd.kf or not len(sh):
                continue
            if sh.max() >= cfg.contained:
                whole += 1
            elif (sh >= 1 - cfg.contained).sum() >= 2 and sh.sum() >= cfg.contained:
                split += 1
        if split > whole:
            out.add(n)
    return out


def _holders(nodes, shares, in_frame, skip: set[int], cfg: GraphConfig):
    """Per node and keyframe: the smallest mask holding it (node index, or -1) and
    every mask holding it (set of node indices), masks of ``skip`` left out."""
    area = [float(nd.mask.sum()) for nd in nodes]
    tight = [{} for _ in nodes]
    held = [{} for _ in nodes]
    for n in range(len(nodes)):
        for k, sh in shares[n].items():
            who = [in_frame[k][j] for j in np.flatnonzero(sh >= cfg.contained)
                   if in_frame[k][j] not in skip]  # fmt: skip
            if who:
                tight[n][k] = min(who, key=lambda m: area[m])
                held[n][k] = set(who)
    return tight, held


def _pairs(nodes: list[Node], voxel: float) -> set[tuple[int, int]]:
    cells: dict[tuple, list[int]] = defaultdict(list)
    for n, nd in enumerate(nodes):
        for c in {tuple(v) for v in np.floor(nd.points / voxel).astype(np.int64)}:
            cells[c].append(n)
    pairs = set()
    for members in cells.values():
        for a_i, a in enumerate(members):
            for b in members[a_i + 1 :]:
                pairs.add((a, b))
    return pairs


def _hull_share(points: np.ndarray, hull_points: np.ndarray) -> float:
    """Share of ``points`` inside the convex hull of ``hull_points`` (0 if flat)."""
    from scipy.spatial import Delaunay, QhullError

    if len(hull_points) < 5:
        return 0.0
    try:
        hull = Delaunay(hull_points)
    except QhullError:
        return 0.0
    return float((hull.find_simplex(points) >= 0).mean())


def _join_unseen(nodes, kind, pairs, tested, several, find, parent, cfg: GraphConfig) -> int:
    """Step 4b: union groups of one generator that are near each other, that no view
    could test, and of which one lies inside the other's convex hull. Returns the
    number of joins."""
    groups: dict[int, list[int]] = defaultdict(list)
    for n in range(len(nodes)):
        if n not in several:
            groups[find(n)].append(n)

    def generator(members):
        votes: dict[str, float] = defaultdict(float)
        for n in members:
            votes[kind[n]] += nodes[n].score * nodes[n].area
        return max(votes, key=votes.get)

    gen = {g: generator(m) for g, m in groups.items()}
    near: set[tuple[int, int]] = set()  # group pairs with nearby nodes
    judged: set[tuple[int, int]] = set()  # ... and with a pair some views could test
    for a, b in pairs:
        if a in several or b in several:
            continue
        ga, gb = find(a), find(b)
        if ga == gb:
            continue
        key = (min(ga, gb), max(ga, gb))
        near.add(key)
        if (a, b) in tested:
            judged.add(key)
    points = {}

    def pts(g):
        if g not in points:
            points[g] = np.concatenate([nodes[n].points for n in groups[g]])
        return points[g]

    joins = 0
    for ga, gb in sorted(near - judged):
        if gen[ga] != gen[gb] or gen[ga] == IGNORE or find(ga) == find(gb):
            continue
        share = max(_hull_share(pts(ga), pts(gb)), _hull_share(pts(gb), pts(ga)))
        if share >= cfg.unseen_contained:
            parent[find(ga)] = find(gb)
            joins += 1
    return joins


def cluster(
    kf_masks: dict[int, dict[int, np.ndarray]],
    dets_by_track: dict,
    prompts: dict[int, str],
    geom: Geometry,
    conf: np.ndarray,
    vocab: Vocabulary,
    cfg: GraphConfig,
) -> tuple[list[dict], list[dict], dict]:
    """(candidates as ``aggregate`` builds objects from, per-track records, stats).

    A candidate: members (tracks), dets (one per mask), votes, generator,
    confidence, masks (keyframe idx -> union), weight, frame_members (keyframe id ->
    its tracks, for crops), node_ids."""
    from real2proc.instances.aggregate import Detection

    rng = np.random.default_rng(0)
    kf_ids = [int(f) for f in geom.frame_ids]
    nodes = _nodes(kf_masks, dets_by_track, kf_ids, geom, conf, cfg, rng)
    valid = np.isfinite(geom.depth) & (geom.depth > 0)
    median_depth = float(np.median(geom.depth[valid]))
    seen, shares, in_frame = _views(nodes, geom, cfg)
    several = _several_objects(nodes, shares, in_frame, cfg)
    tight, held = _holders(nodes, shares, in_frame, several, cfg)
    kind = [vocab.generator(prompts[nd.track]) for nd in nodes]

    def is_part_pair(a, b):
        return kind[b] in cfg.parts.get(kind[a], ()) or kind[a] in cfg.parts.get(kind[b], ())

    parent = list(range(len(nodes)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = _pairs(nodes, cfg.pair_voxel * median_depth)
    edges = 0
    tested = set()  # node pairs some views could judge
    for a, b in pairs:
        if a in several or b in several:
            continue
        obs = set(tight[a]) & set(tight[b])
        if len(obs) < cfg.min_observers:
            continue
        tested.add((a, b))
        if is_part_pair(a, b):
            support = sum(1 for k in obs if held[a][k] & held[b][k])
        else:
            support = sum(1 for k in obs if tight[a][k] == tight[b][k])
        same = kind[a] == kind[b] and cfg.consensus_same_kind is not None
        need = cfg.consensus_same_kind if same else cfg.consensus
        if support >= need * len(obs):
            parent[find(a)] = find(b)
            edges += 1

    unseen_joins = 0
    if cfg.unseen_contained is not None:
        unseen_joins = _join_unseen(nodes, kind, pairs, tested, several, find, parent, cfg)

    groups: dict[int, list[int]] = defaultdict(list)
    for n in range(len(nodes)):
        groups[find(n)].append(n)

    candidates = []
    fate_of_node = {n: "mask of several objects" for n in several}
    for members in groups.values():
        if len(members) == 1 and members[0] in several:
            continue
        votes: dict[str, float] = defaultdict(float)
        for n in members:
            votes[vocab.generator(prompts[nodes[n].track])] += nodes[n].score * nodes[n].area
        generator = max(votes, key=votes.get)
        kfs = {nodes[n].kf for n in members}
        pts = np.concatenate([nodes[n].points for n in members])
        extent = (np.ptp(np.percentile(pts, [5, 95], axis=0), axis=0).max()
                  if len(pts) >= 10 else 0.0)  # fmt: skip
        why = None
        if generator == IGNORE:
            why = "ignored look-alike"
        elif len(kfs) < cfg.min_views:
            why = "seen in too few keyframes"
        elif extent < cfg.min_extent * median_depth:
            why = f"a speck ({extent / median_depth:.3f} x the median depth across)"
        if why:
            fate_of_node.update((n, why) for n in members)
            continue
        masks: dict[int, np.ndarray] = {}
        frame_members: dict[int, set] = defaultdict(set)
        for n in members:
            nd = nodes[n]
            masks[nd.kf] = masks[nd.kf] | nd.mask if nd.kf in masks else nd.mask
            frame_members[kf_ids[nd.kf]].add(nd.track)
        total = sum(votes.values())
        candidates.append({
            "members": sorted({nodes[n].track for n in members}),
            "dets": [Detection(nodes[n].track, kf_ids[nodes[n].kf], nodes[n].score,
                               nodes[n].area, [0, 0, 0, 0]) for n in members],
            "generator": generator,
            "votes": dict(votes),
            "confidence": votes[generator] / total if total > 0 else 0.0,
            "masks": masks,
            "weight": total,
            "frame_members": dict(frame_members),
            "node_ids": members,
        })  # fmt: skip
    candidates.sort(key=lambda c: -c["weight"])

    # per track: which object each of its masks went to
    obj_of_node = {n: oid for oid, c in enumerate(candidates) for n in c["node_ids"]}
    by_track: dict[int, dict[int, object]] = defaultdict(dict)
    for n, nd in enumerate(nodes):
        by_track[nd.track][kf_ids[nd.kf]] = obj_of_node.get(n, fate_of_node.get(n))
    records = []
    for t in sorted(prompts):
        dets = dets_by_track.get(t, [])
        frames = sorted({d.frame_id for d in dets})
        per_kf = by_track.get(t, {})
        objs = [o for o in per_kf.values() if isinstance(o, int)]
        main = max(set(objs), key=objs.count) if objs else next(iter(per_kf.values()), "no masks")
        records.append({
            "track": t,
            "prompt": prompts[t],
            "max_score": round(max((d.score for d in dets), default=0.0), 4),
            "num_frames": len(frames),
            "frames": [frames[0], frames[-1]] if frames else [],
            "keyframes": sorted(per_kf),
            "object": main,
            "object_per_keyframe": {str(k): v for k, v in sorted(per_kf.items())},
        })  # fmt: skip
    stats = {"nodes": len(nodes), "pairs": len(pairs), "edges": edges,
             "unseen_joins": unseen_joins,
             "masks_of_several_objects": len(several),
             "seen_in_own_keyframe": float(np.mean([seen[n, nd.kf] for n, nd in enumerate(nodes)]))
             if nodes else 0.0}  # fmt: skip
    return candidates, records, stats
