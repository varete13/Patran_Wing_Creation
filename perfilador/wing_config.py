"""Validated configuration container for Wing construction."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .airfoil import NACAAirfoil
    from .fea_props import FEAProperties

_VALID_KINDS = {"linear", "quadratic", "cubic", "previous", "next"}
_VALID_SPACING = {"uniform", "cosine"}


@dataclass
class WingConfig:
    """All Wing construction parameters, validated on creation.

    Can be passed to :meth:`Wing.from_config` or used as self-documenting
    configuration before calling ``Wing(span=cfg.span, ...)``.

    Exactly one of *airfoil* or *airfoil_distribution* must be provided.

    Parameters
    ----------
    span : float
        Semi-span in metres (must be > 0).
    n_ribs : int
        Number of evenly-spaced rib stations root to tip (must be >= 2).
    spar_positions : list[float]
        Chordwise spar positions as fractions of chord, all in (0, 1),
        sorted ascending.
    stringer_positions : list[float]
        Chordwise stringer positions as fractions of chord, all in (0, 1).
    chord_distribution : tuple[list[float], list[float]]
        ``(y_stations, values)`` for chord length along the span.
    offset_distribution : tuple[list[float], list[float]]
        ``(y_stations, values)`` for chordwise sweep offset.
    twist_distribution : tuple[list[float], list[float]]
        ``(y_stations, values)`` for geometric twist in radians.
    elevation_distribution : tuple[list[float], list[float]]
        ``(y_stations, values)`` for dihedral elevation.
    airfoil : NACAAirfoil or None
        Constant airfoil used at every station.
    airfoil_distribution : dict[float, str] or None
        ``{y_station: naca_code}`` for spanwise-interpolated profiles.
    n_skin_points : int
        Discretisation points per airfoil surface side (must be >= 4).
    point_spacing : str
        ``"uniform"`` or ``"cosine"`` (LE/TE clustering).
    min_point_spacing : float or None
        Minimum physical distance between profile points in metres.
    wall_thickness : list[float] or dict[float, list[float]] or None
        Hollow-rib wall thickness per section. List = constant along span;
        dict = interpolated.
    inner_cuts : list[tuple[int, int]] or dict[int, list[tuple[int, int]]] or None
        Local-index pairs that split rib sections into sub-sections.
    cut_wall_thickness : list[float] or dict[float, list[float]] or None
        Wall thickness for cut sub-sections.
    wall_thickness_kind : str
        Scipy interpolation kind for wall_thickness along span.
    cut_wall_thickness_kind : str
        Scipy interpolation kind for cut_wall_thickness along span.
    fea_properties : FEAProperties or None
        Material and section properties for BDF export.
    """

    # --- Required --------------------------------------------------------
    span:                   float
    n_ribs:                 int
    spar_positions:         list[float]
    stringer_positions:     list[float]
    chord_distribution:     tuple[list[float], list[float]]
    offset_distribution:    tuple[list[float], list[float]]
    twist_distribution:     tuple[list[float], list[float]]
    elevation_distribution: tuple[list[float], list[float]]

    # --- Optional --------------------------------------------------------
    airfoil:                "NACAAirfoil | None" = None
    airfoil_distribution:   "dict[float, str] | None" = None
    n_skin_points:          int = 100
    point_spacing:          str = "uniform"
    min_point_spacing:      "float | None" = 0.005
    wall_thickness:         "list[float] | dict[float, list[float]] | None" = None
    inner_cuts:             "list[tuple[int, int]] | dict[int, list[tuple[int, int]]] | None" = None
    cut_wall_thickness:     "list[float] | dict[float, list[float]] | None" = None
    wall_thickness_kind:    str = "linear"
    cut_wall_thickness_kind: str = "linear"
    fea_properties:         "FEAProperties | None" = None

    def __post_init__(self) -> None:
        # --- geometry ---
        if self.span <= 0:
            raise ValueError(f"span must be > 0, got {self.span!r}")
        if self.n_ribs < 2:
            raise ValueError(f"n_ribs must be >= 2, got {self.n_ribs!r}")

        # --- spar positions ---
        if not self.spar_positions:
            raise ValueError("spar_positions must not be empty")
        bad_sp = [x for x in self.spar_positions if not (0 < x < 1)]
        if bad_sp:
            raise ValueError(
                f"All spar_positions must be strictly in (0, 1); "
                f"invalid values: {bad_sp}"
            )
        if list(self.spar_positions) != sorted(self.spar_positions):
            raise ValueError(
                f"spar_positions must be sorted ascending; "
                f"got {self.spar_positions}"
            )

        # --- stringer positions ---
        bad_st = [x for x in self.stringer_positions if not (0 < x < 1)]
        if bad_st:
            raise ValueError(
                f"All stringer_positions must be strictly in (0, 1); "
                f"invalid values: {bad_st}"
            )

        # --- airfoil: exactly one source ---
        if self.airfoil is None and self.airfoil_distribution is None:
            raise ValueError(
                "Provide either airfoil= (single NACAAirfoil) "
                "or airfoil_distribution= (dict of span positions → NACA codes)"
            )
        if self.airfoil is not None and self.airfoil_distribution is not None:
            raise ValueError(
                "Provide airfoil= or airfoil_distribution=, not both"
            )

        # --- discretisation ---
        if self.n_skin_points < 4:
            raise ValueError(
                f"n_skin_points must be >= 4, got {self.n_skin_points!r}"
            )
        if self.point_spacing not in _VALID_SPACING:
            raise ValueError(
                f"point_spacing must be one of {sorted(_VALID_SPACING)}, "
                f"got {self.point_spacing!r}"
            )

        # --- interpolation kinds ---
        if self.wall_thickness_kind not in _VALID_KINDS:
            raise ValueError(
                f"wall_thickness_kind must be one of {sorted(_VALID_KINDS)}, "
                f"got {self.wall_thickness_kind!r}"
            )
        if self.cut_wall_thickness_kind not in _VALID_KINDS:
            raise ValueError(
                f"cut_wall_thickness_kind must be one of {sorted(_VALID_KINDS)}, "
                f"got {self.cut_wall_thickness_kind!r}"
            )
