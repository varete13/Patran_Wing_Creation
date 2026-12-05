"""Generate the unified demo-wing config file.

Run this script whenever you change parameters.  It writes a single
``configs/wing_demos.json`` containing all wing variants as a dict keyed by
wing name.  Use ``Wing.from_demos(name)`` to load them.

Usage::

    python scripts/generate_configs.py
"""
import sys
from pathlib import Path

import numpy as np

# Allow running without ``pip install -e .``
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from perfilador import NACAAirfoil, Wing  # noqa: E402

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CONFIGS.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Shared geometry parameters
# ---------------------------------------------------------------------------
span = 35.0

SPARS      = [0.2, 0.65]
STRINGERS  = np.linspace(0.05, 0.8, 8).tolist()

CHORD_DIST = ([0, 5.18, span], [9, 7, 2])
OFFSET_DIST = ([0, 5.18, span], [0, 2.42, 13.06])
TWIST_DIST  = ([0, span], [np.deg2rad(2), -np.deg2rad(4)])
ELEV_DIST   = ([0, span], [0.0, span * np.sin(6 * np.pi / 180)])

BASE = dict(
    span=span,
    n_ribs=10,
    spar_positions=SPARS,
    stringer_positions=STRINGERS,
    chord_distribution=CHORD_DIST,
    offset_distribution=OFFSET_DIST,
    twist_distribution=TWIST_DIST,
    elevation_distribution=ELEV_DIST,
)

# ---------------------------------------------------------------------------
# Entity-budget-optimal skin resolution
# ---------------------------------------------------------------------------
n_sp = Wing.max_skin_points(
    n_ribs=10,
    n_spars=len(SPARS),
    n_stringers=len(STRINGERS),
    max_entities=1_190,
)
print(f"Entity-budget n_skin_points: {n_sp}\n")

# ---------------------------------------------------------------------------
# Wing variants
# ---------------------------------------------------------------------------
configs: dict[str, Wing] = {

    # Constant NACA 6412 profile, coarse skin (demo quality)
    "wing_const": Wing(
        airfoil=NACAAirfoil("6412"),
        n_skin_points=20,
        **BASE,
    ),

    # Profile interpolated 6415 → 4412 → 2409 along the span
    "wing_var": Wing(
        airfoil_distribution={0: "6415", span / 2: "4412", span: "2409"},
        n_skin_points=20,
        **BASE,
    ),

    # Budget-optimal skin, uniform spacing
    "wing_optimized": Wing(
        airfoil=NACAAirfoil("6412"),
        n_skin_points=n_sp,
        **BASE,
    ),

    # Budget-optimal skin, cosine spacing
    "wing_cosine": Wing(
        airfoil=NACAAirfoil("6412"),
        n_skin_points=n_sp,
        point_spacing="cosine",
        **BASE,
    ),

    # Hollow ribs — constant wall thickness per section
    "wing_hollow": Wing(
        airfoil=NACAAirfoil("6412"),
        n_skin_points=n_sp,
        point_spacing="cosine",
        wall_thickness=[0.08, 0.10, 0.06],      # LE, spar box, TE
        **BASE,
    ),

    # Hollow ribs — wall thickness tapers root → tip
    "wing_hollow_var": Wing(
        airfoil=NACAAirfoil("6412"),
        n_skin_points=n_sp,
        point_spacing="cosine",
        wall_thickness={
            0:    [0.10, 0.12, 0.08],           # root:  LE, spar box, TE
            span: [0.05, 0.05, 0.05],           # tip
        },
        **BASE,
    ),

    # Variable airfoil + variable wall thickness
    "wing_combined": Wing(
        airfoil_distribution={
            0:        "6415",
            span / 2: "4412",
            span:     "2409",
        },
        n_skin_points=n_sp,
        point_spacing="cosine",
        wall_thickness={
            0:        [0.20, 0.15, 0.10],       # root
            span / 2: [0.10, 0.08, 0.05],       # mid
            span:     [0.05, 0.05, 0.05],       # tip
        },
        **BASE,
    ),

    # Inner cuts — same cut on every rib (global mode)
    "wing_cuts": Wing(
        airfoil=NACAAirfoil("6412"),
        n_skin_points=n_sp,
        point_spacing="cosine",
        inner_cuts=[(2, 47)],                   # LE section, upper+lower (n_sp = 27)
        **BASE,
    ),

    # Inner cuts + hollow sub-sections (constant wall)
    "wing_cuts_hollow": Wing(
        airfoil=NACAAirfoil("6412"),
        n_skin_points=n_sp,
        point_spacing="cosine",
        inner_cuts=[(2, 47)],
        cut_wall_thickness=[0.15, 0.12, 0.10],  # LE, spar box, TE
        **BASE,
    ),

    # Inner cuts + hollow sub-sections (variable wall)
    "wing_cuts_hollow_var": Wing(
        airfoil=NACAAirfoil("6412"),
        n_skin_points=n_sp,
        point_spacing="cosine",
        inner_cuts=[(2, 47)],
        cut_wall_thickness={
            0:    [0.18, 0.15, 0.12],           # root
            span: [0.08, 0.06, 0.05],           # tip
        },
        **BASE,
    ),

    # Same as wing_cuts_hollow_var, but with a finer skin resolution.
    # Cut pair rescaled for n_skin_points=50 (LE section boundaries shift
    # with resolution; (2, 43) was only valid for n_skin_points=25).
    "wing_cuts_hollow_var_fine": Wing(
        airfoil=NACAAirfoil("6412"),
        n_skin_points=50,
        point_spacing="cosine",
        inner_cuts=[(4, 88)],
        cut_wall_thickness={
            0:    [0.18, 0.15, 0.12],           # root
            span: [0.08, 0.06, 0.05],           # tip
        },
        **BASE,
    ),
}

# ---------------------------------------------------------------------------
# Save unified file
# ---------------------------------------------------------------------------
import json

demos_path = CONFIGS / "wing_demos.json"
unified = {name: wing.to_dict() for name, wing in configs.items()}
with open(demos_path, "w", encoding="utf-8") as fh:
    json.dump(unified, fh, indent=2)

print(f"  saved  {demos_path}  ({len(configs)} wings)")
print(f"\nLoad with:  Wing.from_demos('wing_const')")
