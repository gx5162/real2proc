"""How good an inverse model is, per parameter.

The mean error over a whole encoded vector says little: many params cannot be seen in an
image, and a model that ignores the image scores the same there as a perfect one. So
every param (slot) is scored on its own, against the best guess that ignores the image:

- continuous / integer / vector slots: ``skill = 1 - MAE(model) / MAE(median)``;
- one-hot slots: ``skill = (accuracy - p_mode) / (1 - p_mode)``, p_mode = how often the
  most common class is right.

Skill 0 is "no better than not looking", 1 is exact. The model's point estimate is the
mean of its samples (one-hot: the class with the highest mean).
"""

from __future__ import annotations

import numpy as np


def slot_skill(enc, pred: np.ndarray, x: np.ndarray, mask: np.ndarray,
               prior_x: np.ndarray, prior_mask: np.ndarray, min_count: int = 5) -> list[dict]:  # fmt: skip
    """One row per slot of ``enc`` an image can show (``enc.predicted``). pred [N, K, D]
    (K samples per object), x / mask [N, D] ground truth; prior_x / prior_mask [M, D]:
    the ground truth of many objects, for the guess that ignores the image."""
    rows = []
    for s in enc.slots:
        sl = slice(s.start, s.stop)
        ok, pok = mask[:, s.start] > 0, prior_mask[:, s.start] > 0
        if enc.predicted[s.start] == 0 or ok.sum() < min_count or pok.sum() < min_count:
            continue
        p, t, pr = pred[ok][:, :, sl], x[ok][:, sl], prior_x[pok][:, sl]
        row = {"name": s.name, "kind": s.kind, "n": int(ok.sum())}
        if s.kind == "onehot":
            freq = np.bincount(pr.argmax(-1), minlength=s.size) / len(pr)
            acc = float((p.mean(1).argmax(-1) == t.argmax(-1)).mean())
            base = float((t.argmax(-1) == freq.argmax()).mean())
            row.update(accuracy=acc, baseline=base, skill=(acc - base) / max(1 - base, 1e-6))
        else:
            m = mask[ok][:, sl]
            den = max(float(m.sum()), 1e-6)
            mae = float((np.abs(p.mean(1) - t) * m).sum() / den)
            base = float((np.abs(np.median(pr, 0) - t) * m).sum() / den)
            row.update(mae=mae, baseline=base, skill=1 - mae / max(base, 1e-6),
                       spread=float(p.std(1).mean() / max(pr.std(0).mean(), 1e-6)))  # fmt: skip
        row["skill"] = float(row["skill"])
        rows.append(row)
    return rows


def summarize(rows: list[dict]) -> dict:
    """Mean skill (each slot's clipped to [-1, 1]) and how many slots the model reads."""
    skills = np.clip([r["skill"] for r in rows], -1, 1) if rows else np.zeros(0)
    return {
        "slots": len(rows),
        "skill": float(skills.mean()) if len(skills) else 0.0,
        "skill_gt_0.3": int((skills > 0.3).sum()),
        "skill_lt_0.05": int((skills < 0.05).sum()),
    }
