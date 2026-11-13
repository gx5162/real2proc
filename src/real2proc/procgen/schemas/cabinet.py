"""Parameter schema for Infinigen's articulated cabinet (sim key ``"cabinet"``).

Traced from Infinigen 1.26.0:
- infinigen/assets/sim_objects/cabinet.py               CabinetFactory (sim subclass)
- infinigen/assets/objects/shelves/cabinet.py           CabinetBaseFactory, CabinetDoorBaseFactory
- infinigen/assets/objects/shelves/large_shelf.py       LargeShelfBaseFactory (the carcass)
- infinigen/assets/materials/wood/plywood.py            get_shelf_material

Every sub-factory only samples a value when it is missing from its params dict, so
supplying all non-derived values below makes the build deterministic. Verified by
building the same supplied params under two different seeds: identical geometry.

Ranges below are the hard limits of Infinigen's prior (clip bounds); the probe over 40
seeds (1001-1040) stayed inside them.
"""

from real2proc.procgen.schema import (
    Boolean,
    Categorical,
    Continuous,
    ContinuousList,
    GeneratorSchema,
    Integer,
)

CABINET = GeneratorSchema(
    name="cabinet",
    infinigen_class="infinigen.assets.sim_objects.cabinet.CabinetFactory",
    params=(
        # ---- carcass (LargeShelfBaseFactory, single column) -------------------------
        Continuous(
            "cell_width",
            "coarse",
            "Interior width of the single shelf column.",
            low=0.27,
            high=0.95,
            prior="choice{0.76, 0.36} * clip(N(1, 0.1), 0.75, 1.25); bimodal, support "
            "[0.27, 0.45] U [0.57, 0.95]",
        ),
        Integer(
            "n_cells",
            "coarse",
            "Number of vertical shelf cells (shelves = n_cells + 1 boards).",
            low=3,
            high=6,
            prior="randint(3, 7)",
        ),
        ContinuousList(
            "cell_heights",
            "coarse",
            "Height of each shelf cell, bottom to top.",
            length_param="n_cells",
            low=0.225,
            high=0.375,
            prior="0.3 * clip(N(1, 0.06), 0.75, 1.25), i.i.d. per cell",
        ),
        Continuous(
            "shelf_depth",
            "coarse",
            "Carcass depth.",
            low=0.18,
            high=0.36,
            prior="clip(N(0.26, 0.03), 0.18, 0.36)",
        ),
        Boolean(
            "has_plinth",
            "coarse",
            "Whether the carcass sits on a raised bottom board (else bottom_board_height=0).",
            p_true=0.8,
        ),
        Continuous(
            "plinth_height",
            "coarse",
            "Height of the raised bottom board.",
            low=0.05,
            high=0.11,
            prior="clip(N(0.083, 0.01), 0.05, 0.11)",
            active_if=("has_plinth", "true"),
        ),
        Continuous(
            "plinth_recess",
            "fine",
            "Set-back of the bottom board from the front (bottom_board_y_gap). Affects "
            "geometry even without a plinth: Infinigen still builds a zero-height bottom "
            "board positioned by this gap.",
            low=0.01,
            high=0.05,
            prior="U(0.01, 0.05)",
        ),
        Continuous(
            "side_board_thickness",
            "fine",
            "Thickness of the side panels.",
            low=0.015,
            high=0.025,
            prior="clip(N(0.02, 0.002), 0.015, 0.025)",
        ),
        Continuous(
            "division_board_thickness",
            "fine",
            "Thickness of the shelf boards.",
            low=0.015,
            high=0.025,
            prior="clip(N(0.02, 0.002), 0.015, 0.025)",
        ),
        # ---- doors (CabinetDoorBaseFactory; both doors share one param set) ---------
        Boolean(
            "door_partial",
            "coarse",
            "Doors cover only the lowest 3 cells instead of the full height (open shelves above).",
            p_true=0.5,
            active_if=("n_cells", ">=5"),
        ),
        Boolean(
            "has_mid_rail",
            "coarse",
            "Door has a horizontal middle rail splitting it into lower/upper panels "
            "(Infinigen: has_mid_ramp).",
            p_true=0.6,
        ),
        Boolean(
            "lower_panel_glass",
            "coarse",
            "Lower door panel is glass instead of the frame material.",
            p_true=0.4,
            active_if=("has_mid_rail", "true"),
        ),
        Boolean(
            "upper_panel_glass",
            "coarse",
            "Upper door panel is glass. Always glass if the lower panel is glass; "
            "marginal P = 0.64 (see notes).",
            p_true=0.64,
            active_if=("has_mid_rail", "true"),
        ),
        Continuous(
            "door_thickness",
            "fine",
            "Door frame thickness (edge_thickness_1).",
            low=0.01,
            high=0.02,
            prior="U(0.01, 0.02)",
        ),
        Continuous(
            "door_frame_width",
            "fine",
            "Width of the door's frame rails (edge_width).",
            low=0.03,
            high=0.05,
            prior="U(0.03, 0.05)",
        ),
        Continuous(
            "door_frame_inset",
            "fine",
            "Depth of the frame profile step (edge_thickness_2).",
            low=0.005,
            high=0.01,
            prior="U(0.005, 0.01)",
        ),
        Continuous(
            "door_frame_bevel",
            "fine",
            "Bevel angle of the frame profile (edge_ramp_angle).",
            low=0.6,
            high=0.8,
            prior="U(0.6, 0.8)",
            unit="rad",
        ),
        Continuous(
            "knob_radius",
            "fine",
            "Door knob radius (knob_R).",
            low=0.003,
            high=0.006,
            prior="U(0.003, 0.006)",
        ),
        Continuous(
            "knob_length",
            "fine",
            "Door knob length.",
            low=0.018,
            high=0.035,
            prior="U(0.018, 0.035)",
        ),
        Continuous(
            "hinge_gap",
            "nuisance",
            "Distance of the hinges from the door's top/bottom (attach_height = "
            "[gap, door_height - gap]).",
            low=0.05,
            high=0.15,
            prior="U(0.05, 0.15)",
        ),
        # ---- material ---------------------------------------------------------------
        Categorical(
            "frame_material",
            "coarse",
            "Material class of carcass and door frames (shader variant is seed-controlled).",
            choices=("white", "black_wood", "wood"),
            weights=(0.5, 0.2, 0.3),
        ),
        # ---- hidden hardware (inside the carcass, mm scale) ---------------------------
        Continuous(
            "screw_depth_head",
            "nuisance",
            "Screw head depth.",
            low=0.001,
            high=0.004,
            prior="U(0.001, 0.004)",
        ),
        Continuous(
            "screw_head_radius",
            "nuisance",
            "Screw head radius.",
            low=0.001,
            high=0.004,
            prior="U(0.001, 0.004)",
        ),
        Continuous(
            "screw_width_gap",
            "nuisance",
            "Screw lateral offset.",
            low=0.0,
            high=0.02,
            prior="U(0, 0.02)",
        ),
        Continuous(
            "screw_depth_gap",
            "nuisance",
            "Screw depth offset.",
            low=0.025,
            high=0.06,
            prior="U(0.025, 0.06)",
        ),
        Continuous(
            "attach_length",
            "nuisance",
            "Wall bracket length.",
            low=0.05,
            high=0.1,
            prior="U(0.05, 0.1)",
        ),
        Continuous(
            "attach_width",
            "nuisance",
            "Wall bracket width.",
            low=0.01,
            high=0.025,
            prior="U(0.01, 0.025)",
        ),
        Continuous(
            "attach_thickness",
            "nuisance",
            "Wall bracket thickness.",
            low=0.002,
            high=0.005,
            prior="U(0.002, 0.005)",
        ),
        Continuous(
            "attach_gap", "nuisance", "Wall bracket offset.", low=0.0, high=0.05, prior="U(0, 0.05)"
        ),
        # ---- sim-only joint dynamics (CabinetFactory.sample_joint_parameters) --------
        Continuous(
            "hinge_damping",
            "nuisance",
            "Hinge damping (sim export only).",
            low=800.0,
            high=1200.0,
            prior="U(800, 1200)",
            unit="N*m*s/rad",
        ),
    ),
    derived=(
        "shelf_width = cell_width + 2 * side_board_thickness",
        (
            "shelf_height = sum(cell_heights) + (n_cells + 1) * division_board_thickness "
            "+ bottom_board_height"
        ),
        "num_door = 1 if shelf_width < 0.55 else 2",
        "door_width = shelf_width if num_door == 1 else shelf_width / 2 - 0.0005",
        "door_height = span of all shelf boards, or of the lowest 3 cells if door_partial",
        "board panel materials from frame_material + *_panel_glass",
        "hinge positions, board translations, door board_thickness",
        "hinge stiffness (=0), hinge friction (=1000), joint limits [0, 2.3] rad",
    ),
    seed_controlled=(
        (
            "Shader variant per material class (get_shelf_material): white -> "
            "{shelves_white, rough_plastic} 0.6/0.4; black_wood -> {shelves_black_wood, "
            "wood} 0.6/0.4; wood -> {shelves_wood, wood} 0.6/0.4."
        ),
        "Procedural texture randomness inside each shader.",
    ),
    notes=(
        (
            "CabinetFactory.sample_params builds a 'Dimensions' dict (depth 0.25-0.35, width "
            "0.3-0.7, height 0.9-1.8) and then discards it; it has no effect. True sizes come "
            "from the shelf sampler above."
        ),
        (
            "Infinigen's panel prior: lower = choice{frame, glass} 0.6/0.4; upper = "
            "choice{lower, glass} 0.6/0.4, so P(upper glass) = 0.64. Treated here as two "
            "booleans; the joint prior is not independent."
        ),
        (
            "LargeShelfBaseFactory checks 'back_board_thickness' but sets "
            "'backboard_thickness', so the back board is always 0.01 m."
        ),
        "Cabinet carcass is always a single column (cell_width is a 1-element list).",
        "Both doors use identical params; num_door==1 cabinets hinge on one side only.",
        "Build time ~0.23 s per cabinet (no export); URDF/MJCF export adds ~5 s.",
    ),
)
