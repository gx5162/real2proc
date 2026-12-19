"""Dataset for the shared C1 model over the DI-PCG-layout data from
``synth.objects.datagen``: one item per list line (one view of one object), like
DI-PCG's ``ImageParamsDataset``, for any number of generators.

    ds = ObjectViewsDataset("data/synth/objects", "train", ["box", "cabinet", "door"])
    loader = DataLoader(ds, batch_sampler=GeneratorBatchSampler(ds.generator_ids, 32))
    batch = next(iter(loader))
    # image [B, 3, 224, 224] (DINOv2-normalized, white background), x / x_mask [B, D],
    # generator [B]: every batch holds one generator, so D is the same within a batch

Generator ids and dims come from the dataset's generators.json, the order the model's
``generator_dims`` must use. Noise / augmentation is not applied yet.

Splits: "train", and "val" / "test", the two halves of the rendered test split (by
object, ``split_held_out``): val for choosing checkpoints and settings during
development, test for the final scores (scripts/eval_inverse.py). "held_out" is the
whole rendered test split (val + test), for a run that chooses nothing on it
(scripts/train_ablation.py).
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np

from real2proc.synth.objects.datagen import LIST_FILES

SPLITS = ("train", "val", "test", "held_out")
DINO_SIZE = 224
DINO_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DINO_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_generators(root) -> list[dict]:
    """generators.json entries (name, id, dim, offset, encoding, train / test counts)."""
    return json.loads((Path(root) / "generators.json").read_text())["generators"]


def split_held_out(sample_ids) -> dict[str, list[str]]:
    """The rendered test split's objects of one generator -> {"val": [...], "test": [...]}:
    ordered by a hash of the id, the first half (rounded down) is val, the rest test.
    Fixed per object, so adding objects moves few others."""
    ids = sorted(set(sample_ids), key=lambda s: (zlib.crc32(s.encode()), s))
    half = len(ids) // 2
    return {"val": sorted(ids[:half]), "test": sorted(ids[half:])}


def to_dino_input(rgba: np.ndarray) -> np.ndarray:
    """RGBA uint8 [H, W, 4] -> float32 [3, 224, 224]: composited on white (as DI-PCG),
    resized, normalized for DINOv2."""
    from PIL import Image

    rgb = rgba[..., :3].astype(np.float32) / 255
    a = rgba[..., 3:].astype(np.float32) / 255
    rgb = rgb * a + (1 - a)
    img = Image.fromarray((rgb * 255).round().astype(np.uint8))
    img = img.resize((DINO_SIZE, DINO_SIZE), Image.BICUBIC)
    rgb = (np.asarray(img, dtype=np.float32) / 255 - DINO_MEAN) / DINO_STD
    return rgb.transpose(2, 0, 1).copy()


class ObjectViewsDataset:
    """One item per view: {"image", "x", "x_mask", "generator", "sample"}.

    ``split``: "train", "val", "test" or "held_out" (module docstring). ``generators``:
    names to use (default: every generator with rendered data for ``split``).
    ``max_objects``: keep only the first this many objects of each generator (by id, so
    every run and every model sees the same ones). Raises if a generator's data was
    encoded with another schema / layout than the current one."""

    def __init__(self, root, split: str = "train", generators: list[str] | None = None,
                 max_objects: int | None = None):  # fmt: skip
        from real2proc.inverse.encoding import ParamEncoding
        from real2proc.procgen.schema import SCHEMAS

        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        rendered = "train" if split == "train" else "test"  # the list file to read
        self.root = Path(root)
        self.split = split
        self.index = {g["name"]: g for g in load_generators(root)}
        if generators is None:
            generators = [n for n, g in self.index.items() if g.get(rendered, 0) > 0]
        self.generators = list(generators)
        self.items: list[tuple[str, str]] = []  # (generator, list line)
        for name in self.generators:
            g = self.index[name]
            current = ParamEncoding(SCHEMAS[name]).fingerprint
            if g["encoding"] != current:
                raise ValueError(
                    f"{name}: data encoded with {g['encoding']}, current encoding is {current}"
                )
            lines = (self.root / name / LIST_FILES[rendered]).read_text().split()
            if split in ("val", "test"):
                keep = set(split_held_out(line.split("/")[0] for line in lines)[split])
                lines = [line for line in lines if line.split("/")[0] in keep]
            if max_objects is not None:
                keep = set(sorted({line.split("/")[0] for line in lines})[:max_objects])
                lines = [line for line in lines if line.split("/")[0] in keep]
            self.items += [(name, line) for line in lines]
        self.generator_ids = np.array([self.index[n]["id"] for n, _ in self.items])
        self._meta: dict[str, dict] = {}

    def __len__(self):
        return len(self.items)

    def object_labels(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(x [M, D], x_mask [M, D]): one row per object of generator ``name``."""
        ids = sorted({line.split("/")[0] for n, line in self.items if n == name})
        metas = [self._sample_meta(name, sid) for sid in ids]
        return (np.array([m["x"] for m in metas], dtype=np.float32),
                np.array([m["x_mask"] for m in metas], dtype=np.float32))  # fmt: skip

    def _sample_meta(self, name: str, sid: str) -> dict:
        key = f"{name}/{sid}"
        if key not in self._meta:
            self._meta[key] = json.loads((self.root / name / sid / "sample.json").read_text())
        return self._meta[key]

    def __getitem__(self, i: int) -> dict:
        from PIL import Image

        name, line = self.items[i]
        sid = line.split("/")[0]
        meta = self._sample_meta(name, sid)
        rgba = np.asarray(Image.open(self.root / name / line).convert("RGBA"))
        return {
            "image": to_dino_input(rgba),
            "x": np.asarray(meta["x"], dtype=np.float32),
            "x_mask": np.asarray(meta["x_mask"], dtype=np.float32),
            "generator": self.index[name]["id"],
            "sample": f"{name}/{sid}",
        }


class GeneratorBatchSampler:
    """Batches of indices that share a generator (so the param length is the same
    within a batch). Each epoch: indices shuffled within each generator, cut into
    batches, batches shuffled across generators. Generators are seen in proportion to
    their data."""

    def __init__(self, generator_ids, batch_size: int, shuffle: bool = True,
                 drop_last: bool = False, seed: int = 0):  # fmt: skip
        self.groups = {
            int(g): np.flatnonzero(np.asarray(generator_ids) == g) for g in np.unique(generator_ids)
        }
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.rng = np.random.default_rng(seed)

    def _batches(self) -> list[np.ndarray]:
        out = []
        for idx in self.groups.values():
            if self.shuffle:
                idx = self.rng.permutation(idx)
            for k in range(0, len(idx), self.batch_size):
                b = idx[k : k + self.batch_size]
                if len(b) == self.batch_size or not self.drop_last:
                    out.append(b)
        if self.shuffle:
            out = [out[j] for j in self.rng.permutation(len(out))]
        return out

    def __iter__(self):
        for b in self._batches():
            yield b.tolist()

    def __len__(self):
        n = 0
        for idx in self.groups.values():
            full, rest = divmod(len(idx), self.batch_size)
            n += full + (rest > 0 and not self.drop_last)
        return n
