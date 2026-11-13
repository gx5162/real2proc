"""Drawer adapter: schema params -> DrawerFactory node-graph inputs.

DrawerFactory.create_asset ignores its ``asset_params`` argument and always calls
``self.sample_parameters()``, so we replace that method on the instance with one that
returns our inputs. Materials are instantiated inside it, i.e. inside spawn_asset's
FixedSeed / GarbageCollect block, exactly like the native path.
"""

from __future__ import annotations

import numpy as np

from real2proc.procgen.adapters.base import Adapter, make_material
from real2proc.procgen.schemas.drawer import DRAWER

BODY_REGISTRY = "shelf_board"
HANDLE_REGISTRY = "hard_materials"


class DrawerAdapter(Adapter):
    schema = DRAWER

    def sample(self, rng: np.random.Generator) -> dict:
        def cat(name):
            c = self.schema[name]
            return str(rng.choice(c.choices, p=c.probs))

        p = {
            "depth": float(rng.uniform(0.4, 0.8)),
            "width": float(rng.uniform(0.7, 1.5)),
            "height": float(rng.uniform(0.6, 1.3)),
            "board_thickness": float(rng.uniform(0.02, 0.08)),
            "bottom_offset": float(rng.uniform(0.0, 0.3)),
            "n_rows": int(rng.integers(1, 4)),
            "n_columns": int(rng.integers(1, 4)),
            "front_scale_x": float(rng.uniform(0.6, 0.97)),
            "front_scale_y": float(rng.uniform(0.6, 0.97)),
            "body_material": cat("body_material"),
            "drawer_material_differs": bool(rng.random() < 0.5),
            "handle_material": cat("handle_material"),
            "slider_damping": float(rng.uniform(100.0, 200.0)),
        }
        if p["drawer_material_differs"]:
            p["drawer_material"] = cat("drawer_material")
        return p

    def to_graph_inputs(self, params: dict, materials: bool = True) -> dict:
        p = params
        inputs = {
            "Size": (p["depth"], p["width"], p["height"]),
            "Thickness": p["board_thickness"],
            "Bottom Offset": p["bottom_offset"],
            "Num Rows": int(p["n_rows"]),
            "Num Columns": int(p["n_columns"]),
            "Drawer X Cut Scale": p["front_scale_x"],
            "Drawer Y Cut Scale": p["front_scale_y"],
            "Handle Type": 0,
        }
        if materials:
            body = make_material(BODY_REGISTRY, p["body_material"])
            drawer = (
                make_material(BODY_REGISTRY, p["drawer_material"])
                if p["drawer_material_differs"]
                else body
            )
            inputs["Base Material"] = body
            inputs["Drawer Material"] = drawer
            inputs["Handle Material"] = make_material(HANDLE_REGISTRY, p["handle_material"])
        return inputs

    @property
    def factory_class(self):
        from infinigen.assets.sim_objects.drawer import DrawerFactory

        return DrawerFactory

    def joint_params(self, params: dict) -> dict:
        return {
            "drawer_slider": {
                "stiffness": 0.0,
                "damping": float(params["slider_damping"]),
                "friction": 1000.0,
            }
        }

    def make_factory(self, params: dict, seed: int):
        from infinigen.assets.sim_objects.drawer import DrawerFactory

        fac = DrawerFactory(seed)
        fac.sample_parameters = lambda: self.to_graph_inputs(params)
        return fac

    def native_build(self, seed: int):
        """Native build; material classes cannot be read back from bpy materials, so
        the returned params use placeholder materials (geometry is unaffected)."""
        from infinigen.assets.sim_objects.drawer import DrawerFactory

        fac = DrawerFactory(seed)
        captured: dict = {}
        native = fac.sample_parameters

        def capture():
            captured.update(native())
            return captured

        fac.sample_parameters = capture
        obj = fac.spawn_asset(i=0)
        c = captured
        p = {
            "depth": float(c["Size"][0]),
            "width": float(c["Size"][1]),
            "height": float(c["Size"][2]),
            "board_thickness": float(c["Thickness"]),
            "bottom_offset": float(c["Bottom Offset"]),
            "n_rows": int(c["Num Rows"]),
            "n_columns": int(c["Num Columns"]),
            "front_scale_x": float(c["Drawer X Cut Scale"]),
            "front_scale_y": float(c["Drawer Y Cut Scale"]),
            "body_material": "WhitePlywood",
            "drawer_material_differs": False,
            "handle_material": "MetalBasic",
            "slider_damping": 150.0,
        }
        return obj, p
