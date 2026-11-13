"""Cabinet adapter: schema params -> CabinetFactory sub-factory param dicts.

CabinetBaseFactory and its shelf / door sub-factories only sample a value when it is
missing from their params dict, so we pre-fill every value:

- ``factory.shelf_fac.params``  carcass (LargeShelfBaseFactory.get_asset_params)
- ``factory.door_params``       doors   (CabinetBaseFactory.get_door_params,
                                         CabinetDoorBaseFactory.get_asset_params)
- ``factory.mat_params``        frame material class
"""

from __future__ import annotations

import numpy as np

from real2proc.procgen.adapters.base import Adapter
from real2proc.procgen.schemas.cabinet import CABINET


def _clip_normal(rng, mean, std, low, high):
    return float(np.clip(rng.normal(mean, std), low, high))


def _door_height(params: dict) -> float:
    """Reproduces CabinetBaseFactory.get_door_params from the shelf board positions."""
    t = params["division_board_thickness"]
    h = params["cell_heights"]
    if params.get("door_partial", False):
        return float(sum(h[:3]) + 4 * t)
    return float(sum(h) + (len(h) + 1) * t)


def n_doors(params: dict) -> int:
    """Derived door count (CabinetBaseFactory.get_door_params; one cell column)."""
    return 1 if params["cell_width"] + 2 * params["side_board_thickness"] < 0.55 else 2


class CabinetAdapter(Adapter):
    schema = CABINET

    def sample(self, rng: np.random.Generator) -> dict:
        p: dict = {}
        p["cell_width"] = float(rng.choice([0.76, 0.36])) * _clip_normal(rng, 1.0, 0.1, 0.75, 1.25)
        p["n_cells"] = int(rng.integers(3, 7))
        p["cell_heights"] = [
            0.3 * _clip_normal(rng, 1.0, 0.06, 0.75, 1.25) for _ in range(p["n_cells"])
        ]
        p["shelf_depth"] = _clip_normal(rng, 0.26, 0.03, 0.18, 0.36)
        p["has_plinth"] = bool(rng.random() < 0.8)
        if p["has_plinth"]:
            p["plinth_height"] = _clip_normal(rng, 0.083, 0.01, 0.05, 0.11)
        p["plinth_recess"] = float(rng.uniform(0.01, 0.05))
        p["side_board_thickness"] = _clip_normal(rng, 0.02, 0.002, 0.015, 0.025)
        p["division_board_thickness"] = _clip_normal(rng, 0.02, 0.002, 0.015, 0.025)
        if p["n_cells"] >= 5:
            p["door_partial"] = bool(rng.random() < 0.5)
        p["has_mid_rail"] = bool(rng.random() < 0.6)
        if p["has_mid_rail"]:
            p["lower_panel_glass"] = bool(rng.random() < 0.4)
            p["upper_panel_glass"] = p["lower_panel_glass"] or bool(rng.random() < 0.4)
        p["door_thickness"] = float(rng.uniform(0.01, 0.02))
        p["door_frame_width"] = float(rng.uniform(0.03, 0.05))
        p["door_frame_inset"] = float(rng.uniform(0.005, 0.01))
        p["door_frame_bevel"] = float(rng.uniform(0.6, 0.8))
        p["knob_radius"] = float(rng.uniform(0.003, 0.006))
        p["knob_length"] = float(rng.uniform(0.018, 0.035))
        p["hinge_gap"] = float(rng.uniform(0.05, 0.15))
        fm = self.schema["frame_material"]
        p["frame_material"] = str(rng.choice(fm.choices, p=fm.probs))
        p["screw_depth_head"] = float(rng.uniform(0.001, 0.004))
        p["screw_head_radius"] = float(rng.uniform(0.001, 0.004))
        p["screw_width_gap"] = float(rng.uniform(0.0, 0.02))
        p["screw_depth_gap"] = float(rng.uniform(0.025, 0.06))
        p["attach_length"] = float(rng.uniform(0.05, 0.1))
        p["attach_width"] = float(rng.uniform(0.01, 0.025))
        p["attach_thickness"] = float(rng.uniform(0.002, 0.005))
        p["attach_gap"] = float(rng.uniform(0.0, 0.05))
        p["hinge_damping"] = float(rng.uniform(800.0, 1200.0))
        return p

    def to_infinigen(self, params: dict) -> tuple[dict, dict, dict]:
        """Return (shelf_params, door_params, mat_params) for CabinetFactory."""
        p = params
        has_plinth = p["has_plinth"]
        shelf = {
            "shelf_cell_width": [p["cell_width"]],
            "shelf_cell_height": list(p["cell_heights"]),
            "shelf_depth": p["shelf_depth"],
            "side_board_thickness": p["side_board_thickness"],
            "division_board_thickness": p["division_board_thickness"],
            "bottom_board_height": p["plinth_height"] if has_plinth else 0.0,
            "bottom_board_y_gap": p["plinth_recess"],
            "screw_depth_head": p["screw_depth_head"],
            "screw_head_radius": p["screw_head_radius"],
            "screw_width_gap": p["screw_width_gap"],
            "screw_depth_gap": p["screw_depth_gap"],
            "attach_length": p["attach_length"],
            "attach_width": p["attach_width"],
            "attach_thickness": p["attach_thickness"],
            "attach_gap": p["attach_gap"],
        }
        door_height = _door_height(p)
        frame = p["frame_material"]
        if p["has_mid_rail"]:
            lower = "glass" if p["lower_panel_glass"] else frame
            upper = "glass" if (p["upper_panel_glass"] or p["lower_panel_glass"]) else lower
            board_material = [lower, upper]
        else:
            board_material = [frame]
        door = {
            "door_height": door_height,
            "edge_thickness_1": p["door_thickness"],
            "edge_width": p["door_frame_width"],
            "edge_thickness_2": p["door_frame_inset"],
            "edge_ramp_angle": p["door_frame_bevel"],
            "knob_R": p["knob_radius"],
            "knob_length": p["knob_length"],
            "attach_height": [p["hinge_gap"], door_height - p["hinge_gap"]],
            "has_mid_ramp": p["has_mid_rail"],
            "board_material": board_material,
            "frame_material": frame,
        }
        mat = {"frame_material": frame}
        return shelf, door, mat

    @property
    def factory_class(self):
        from infinigen.assets.sim_objects.cabinet import CabinetFactory

        return CabinetFactory

    def joint_params(self, params: dict) -> dict:
        # Infinigen draws the two hinges' damping independently; we use one value.
        hinge = {"stiffness": 0.0, "damping": float(params["hinge_damping"]), "friction": 1000.0}
        return {"cabinet_hinge": dict(hinge), "cabinet_hinge_multiple": dict(hinge)}

    def make_factory(self, params: dict, seed: int):
        from infinigen.assets.sim_objects.cabinet import CabinetFactory

        shelf, door, mat = self.to_infinigen(params)
        fac = CabinetFactory(seed)
        fac.shelf_fac.params = shelf
        fac.door_params = door
        fac.mat_params = mat
        return fac

    def native_build(self, seed: int):
        from infinigen.assets.sim_objects.cabinet import CabinetFactory

        fac = CabinetFactory(seed)
        obj = fac.spawn_asset(i=0)
        s, d = fac.shelf_params, fac.door_params
        n = len(s["shelf_cell_height"])
        p = {
            "cell_width": float(s["shelf_cell_width"][0]),
            "n_cells": n,
            "cell_heights": [float(h) for h in s["shelf_cell_height"]],
            "shelf_depth": float(s["shelf_depth"]),
            "has_plinth": bool(s["bottom_board_height"] > 0),
            "side_board_thickness": float(s["side_board_thickness"]),
            "division_board_thickness": float(s["division_board_thickness"]),
            "has_mid_rail": bool(d["has_mid_ramp"]),
            "door_thickness": float(d["edge_thickness_1"]),
            "door_frame_width": float(d["edge_width"]),
            "door_frame_inset": float(d["edge_thickness_2"]),
            "door_frame_bevel": float(d["edge_ramp_angle"]),
            "knob_radius": float(d["knob_R"]),
            "knob_length": float(d["knob_length"]),
            "hinge_gap": float(d["attach_height"][0]),
            "frame_material": str(fac.mat_params["frame_material"]),
            "hinge_damping": 1000.0,  # not part of the build
        }
        for k in (
            "screw_depth_head",
            "screw_head_radius",
            "screw_width_gap",
            "screw_depth_gap",
            "attach_length",
            "attach_width",
            "attach_thickness",
            "attach_gap",
        ):
            p[k] = float(s[k])
        if p["has_plinth"]:
            p["plinth_height"] = float(s["bottom_board_height"])
        p["plinth_recess"] = float(s["bottom_board_y_gap"])
        if n >= 5:
            p["door_partial"] = False
            p["door_partial"] = bool(abs(d["door_height"] - _door_height(p)) > 1e-6)
        if p["has_mid_rail"]:
            # board_material holds bpy materials by now; glass shaders are named shader_glass*
            names = [m.name.lower() for m in d["board_material"]]
            p["lower_panel_glass"] = "glass" in names[0]
            p["upper_panel_glass"] = "glass" in names[1]
        return obj, p
