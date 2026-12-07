"""Video -> keyframes (OpenCV). Keyframes are RGB uint8 arrays; frame ids are indices
into the decoded video. Frames come out the way the video is shown (its rotation tag is
applied). Videos are filmed in landscape (README, "Filming").

Selection is uniform in time for now. Motion-based selection (subsample by camera
motion, drop blurry frames) is a planned improvement.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from real2proc.io.geometry import frame_path


def count_frames(video: str | Path) -> int:
    """Number of decodable frames. Decodes the whole video: container metadata
    (CAP_PROP_FRAME_COUNT) is often wrong for phone videos."""

    cap = _open(video)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n


def uniform_ids(num_frames: int, num_keyframes: int) -> np.ndarray:
    """``num_keyframes`` evenly spaced frame ids in [0, num_frames), first and last included."""
    if num_frames <= 0:
        raise ValueError("video has no frames")
    k = min(num_keyframes, num_frames)
    return np.unique(np.round(np.linspace(0, num_frames - 1, k)).astype(np.int64))


def read_frames(video: str | Path, frame_ids) -> list[np.ndarray]:
    """Decode the given frame ids (sorted, unique) as RGB uint8 arrays, in one pass."""
    import cv2

    wanted = sorted({int(i) for i in frame_ids})
    cap = _open(video)
    out, idx = [], 0
    for target in wanted:
        while idx < target:
            if not cap.grab():
                break
            idx += 1
        ok, bgr = cap.read()
        if not ok:
            cap.release()
            raise ValueError(f"{video}: could not decode frame {target}")
        idx += 1
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def select_keyframes(video: str | Path, num_keyframes: int = 48):
    """Uniformly spaced keyframes -> (frame_ids (K,), images [K x (H, W, 3) uint8])."""
    ids = uniform_ids(count_frames(video), num_keyframes)
    return ids, read_frames(video, ids)


def save_frames(frames_dir: str | Path, frame_ids, images):
    """Write keyframes as ``<frames_dir>/<frame_id:06d>.png``."""
    import cv2

    Path(frames_dir).mkdir(parents=True, exist_ok=True)
    for i, img in zip(frame_ids, images):
        cv2.imwrite(str(frame_path(frames_dir, i)), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def load_frames(frames_dir: str | Path, frame_ids) -> np.ndarray:
    """(K, H, W, 3) uint8 RGB keyframes previously written by ``save_frames``."""
    import cv2

    imgs = []
    for i in frame_ids:
        p = frame_path(frames_dir, i)
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(p)
        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return np.stack(imgs)


def _open(video):
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    # apply the rotation tag (some OpenCV builds leave this off): a phone filming in
    # landscape the other way round tags the video 180 degrees; decoded upside down,
    # image-down is not world-down and the gravity guess and floor tests fail
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap
