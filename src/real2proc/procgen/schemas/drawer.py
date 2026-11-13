"""Parameter schema for Infinigen's articulated chest of drawers (sim key ``"drawer"``).

Traced from Infinigen 1.26.0, infinigen/assets/sim_objects/drawer.py (DrawerFactory).
A transpiled node-graph generator: ``sample_parameters()`` returns the graph's inputs
directly, and the graph contains no further randomness, so the inputs fully determine
the geometry.

Graph input "Size" is (depth, width, height) in metres along (x, y, z); verified by
building Size=(0.5, 1.0, 0.8) and measuring the body.
"""

from real2proc.procgen.schema import (
    Boolean,
    Categorical,
    Continuous,
    GeneratorSchema,
    Integer,
)

# infinigen.assets.composition.material_assignments.shelf_board (class name, weight)
SHELF_BOARD_MATERIALS = (
    ("MetalBasic", 3.0),
    ("BrushedMetal", 2.0),
    ("GalvanizedMetal", 1.0),
    ("GrainedMetal", 1.0),
    ("HammeredMetal", 0.7),
    ("BrushedBlackMetal", 0.3),
    ("Plastic", 1.0),
    ("PlasticRough", 1.0),
    ("PlasticTranslucent", 1.0),
    ("GlassVolume", 1.0),
    ("Wood", 5.0),
    ("WhitePlywood", 10.0),
    ("BlackPlywood", 10.0),
    ("BlondePlywood", 10.0),
)

# infinigen.assets.composition.material_assignments.hard_materials (class name, weight)
HARD_MATERIALS = (
    ("MetalBasic", 1.0),
    ("BrushedMetal", 1.0),
    ("GalvanizedMetal", 1.0),
    ("GrainedMetal", 1.0),
    ("HammeredMetal", 1.0),
    ("BrushedBlackMetal", 1.0),
    ("Wood", 2.0),
    ("WhitePlywood", 2.0),
    ("BlackPlywood", 2.0),
    ("BlondePlywood", 2.0),
    ("Plastic", 1.0),
    ("PlasticRough", 1.0),
    ("PlasticTranslucent", 1.0),
)


def _materials(name, tier, doc, registry, **kw):
    return Categorical(
        name,
        tier,
        doc,
        choices=tuple(n for n, _ in registry),
        weights=tuple(w for _, w in registry),
        **kw,
    )


DRAWER = GeneratorSchema(
    name="drawer",
    infinigen_class="infinigen.assets.sim_objects.drawer.DrawerFactory",
    params=(
        Continuous(
            "depth", "coarse", "Body depth (Size[0], x).", low=0.4, high=0.8, prior="U(0.4, 0.8)"
        ),
        Continuous(
            "width", "coarse", "Body width (Size[1], y).", low=0.7, high=1.5, prior="U(0.7, 1.5)"
        ),
        Continuous(
            "height", "coarse", "Body height (Size[2], z).", low=0.6, high=1.3, prior="U(0.6, 1.3)"
        ),
        Integer("n_rows", "coarse", "Rows of drawers.", low=1, high=3, prior="randint(1, 4)"),
        Integer("n_columns", "coarse", "Columns of drawers.", low=1, high=3, prior="randint(1, 4)"),
        Continuous(
            "bottom_offset",
            "coarse",
            "Raised base below the drawer stack (Bottom Offset).",
            low=0.0,
            high=0.3,
            prior="U(0, 0.3)",
        ),
        Continuous(
            "board_thickness",
            "fine",
            "Carcass board thickness (Thickness).",
            low=0.02,
            high=0.08,
            prior="U(0.02, 0.08)",
        ),
        Continuous(
            "front_scale_x",
            "fine",
            "Drawer front size relative to its cell, horizontal (Drawer X Cut Scale).",
            low=0.6,
            high=0.97,
            prior="U(0.6, 0.97)",
            unit="ratio",
        ),
        Continuous(
            "front_scale_y",
            "fine",
            "Drawer front size relative to its cell, vertical (Drawer Y Cut Scale).",
            low=0.6,
            high=0.97,
            prior="U(0.6, 0.97)",
            unit="ratio",
        ),
        _materials(
            "body_material",
            "coarse",
            "Carcass material class (shader instance is seed-controlled).",
            SHELF_BOARD_MATERIALS,
        ),
        Boolean(
            "drawer_material_differs",
            "coarse",
            "Drawer fronts use a different material from the body.",
            p_true=0.5,
        ),
        _materials(
            "drawer_material",
            "coarse",
            "Drawer front material class.",
            SHELF_BOARD_MATERIALS,
            active_if=("drawer_material_differs", "true"),
        ),
        _materials(
            "handle_material",
            "fine",
            "Handle material class.",
            HARD_MATERIALS,
        ),
        Continuous(
            "slider_damping",
            "nuisance",
            "Drawer slide damping (sim export only).",
            low=100.0,
            high=200.0,
            prior="U(100, 200)",
            unit="N*s/m",
        ),
    ),
    derived=(
        "Handle Type = 0 (constant)",
        "slider stiffness (=0), friction (=1000), joint limits (from the graph)",
    ),
    seed_controlled=("Shader parameters inside each material class instance.",),
    notes=(
        (
            "Infinigen bug: sample_parameters assigns the body sample to 'Handle Material' and "
            "the handle sample to 'Base Material'. This schema follows the evident intent "
            "(body ~ shelf_board, handle ~ hard_materials) and the adapter maps them to the "
            "correct graph inputs, so our prior over materials differs from native Infinigen."
        ),
        (
            "Infinigen bug: DrawerFactory.create_asset ignores its asset_params argument; the "
            "adapter injects params by replacing sample_parameters on the factory instance."
        ),
        (
            "The evaluated mesh contains isolated single-vertex joint markers (kinematic "
            "metadata) outside the body; ignore vertices not used by any face when measuring."
        ),
    ),
)
