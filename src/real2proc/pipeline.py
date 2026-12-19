"""End-to-end Real2Proc runner: stages A (geometry) through E (assembly).

Each stage reads the previous stage's outputs from disk (formats defined in
real2proc.io) and caches its own, so stages can run in different conda envs. The
runner calls each stage's script in turn and skips a stage whose output exists
(``force`` reruns the chosen stages).

    from real2proc.pipeline import run
    run("kitchen.mp4", "outputs/scenes/kitchen", known=["door=2.03"])
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


@dataclass(frozen=True)
class Stage:
    name: str
    script: str
    output: str  # file in the scene directory that marks the stage as done
    description: str


STAGES = (
    Stage("geometry", "run_geometry.py", "geometry.npz", "A: cameras and depth (VGGT)"),
    Stage("instances", "run_instances.py", "instances.json", "B: objects (SAM 3)"),
    Stage("scale", "run_scale.py", "scale.json", "metric scale and gravity"),
    Stage("room", "run_room.py", "room.json", "walls, height and type of the room"),
    Stage("inverse", "run_inverse.py", "params.json", "C: generator params + assets"),
    Stage("placement", "run_placement.py", "placements.json", "D: pose and size per object"),
    Stage("assembly", "run_assembly.py", "scene.json", "E: scene.json, sim/, glb, blend"),
)
NAMES = [s.name for s in STAGES]


def stage_args(
    stage: Stage,
    video: str | None,
    scene: Path,
    known: list[str] | None = None,
    scale: float | None = None,
    camera_height: float | None = None,
    num_keyframes: int | None = None,
) -> list[str]:
    """Command-line arguments of one stage's script."""
    if stage.name == "geometry":
        if video is None:
            raise ValueError("the geometry stage needs the video")
        args = [video, "-o", str(scene)]
        if num_keyframes is not None:
            args += ["--num-keyframes", str(num_keyframes)]
        return args
    args = [str(scene)]
    if stage.name == "instances":
        if video is None:
            raise ValueError("the instances stage needs the video")
        args += ["--video", video]
    elif stage.name == "scale":
        if known:
            args += ["--known", *known]
        if scale is not None:
            args += ["--scale", str(scale)]
        if camera_height is not None:
            args += ["--camera-height", str(camera_height)]
    elif stage.name == "inverse":
        args += ["--export"]  # placement needs the assets
    return args


def run(
    video: str | None,
    scene: str | Path,
    first: str = NAMES[0],
    last: str = NAMES[-1],
    force: bool = False,
    python: str = sys.executable,
    log=print,
    **kwargs,
) -> None:
    """Run stages ``first`` .. ``last`` (names in ``NAMES``); raises
    subprocess.CalledProcessError when a stage fails. ``kwargs`` go to ``stage_args``
    (known, scale, camera_height, num_keyframes)."""
    scene = Path(scene)
    chosen = STAGES[NAMES.index(first) : NAMES.index(last) + 1]
    if not chosen:
        raise ValueError(f"stage {first!r} comes after {last!r}")
    for stage in chosen:
        if (scene / stage.output).exists() and not force:
            log(f"=== {stage.name}: {scene / stage.output} exists, skipping", flush=True)
            continue
        cmd = [python, str(SCRIPTS / stage.script), *stage_args(stage, video, scene, **kwargs)]
        if force:
            cmd.append("--force")
        log(f"\n=== {stage.name} ({stage.description})\n$ {' '.join(cmd)}", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True)
        if not (scene / stage.output).exists():
            raise RuntimeError(f"stage {stage.name} finished without writing {stage.output}")
        log(f"=== {stage.name} done ({time.time() - t0:.0f} s)", flush=True)
