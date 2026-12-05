"""Validated configuration container for Wing construction.

:class:`WingConfig` is the **single source of truth** for every parameter
that defines a :class:`~perfilador.wing.Wing`:

* validation and type normalisation happen once, in ``__post_init__``;
* JSON (de)serialisation lives here (:meth:`to_dict` / :meth:`from_dict`),
  versioned with :data:`SCHEMA_VERSION`;
* the dataclass is frozen — derive variants with :func:`dataclasses.replace`.

Adding a new wing parameter therefore means: add the field here (plus its
validation / serialisation if it is not a plain JSON value) and consume it
in ``Wing``.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import numpy as np

from .airfoil import Airfoil, airfoil_from_spec
from .fea_props import FEAProperties

#: Current version of the JSON layout written by :meth:`WingConfig.to_dict`.
#: Dicts without ``schema_version`` are treated as version 0 (same layout).
SCHEMA_VERSION = 1

_VALID_KINDS = {"linear", "quadratic", "cubic", "previous", "next"}
_VALID_SPACING = {"uniform", "cosine"}
_DISTRIBUTIONS = (
    "chord_distribution",
    "offset_distribution",
    "twist_distribution",
    "elevation_distribution",
)


# ---------------------------------------------------------------------------
# Normalisation helpers
# ---------------------------------------------------------------------------

def _floats(values) -> list[float]:
    return [float(v) for v in np.asarray(values, dtype=float).ravel()]


def _thickness(value, n_sections: int, name: str):
    """list → list[float]; dict → {float: list[float]}; validates lengths."""
    if value is None:
        return None
    if isinstance(value, dict):
        out = {float(k): _floats(v) for k, v in value.items()}
        bad = {k: len(v) for k, v in out.items() if len(v) != n_sections}
        if bad:
            raise ValueError(
                f"Each entry in {name} must have {n_sections} values "
                f"(one per section); wrong lengths at stations {bad}"
            )
        return dict(sorted(out.items()))
    out = _floats(value)
    if len(out) != n_sections:
        raise ValueError(
            f"{name} must have {n_sections} values (one per section), "
            f"got {len(out)}"
        )
    return out


def _pairs(pairs, where: str, name: str = "inner_cuts", conv=int) -> list[tuple]:
    out = []
    for p in pairs:
        p = tuple(p)
        if len(p) != 2:
            raise ValueError(f"{name}{where}: each cut must be a pair, got {p!r}")
        out.append((conv(p[0]), conv(p[1])))
    return out


def _xc(v) -> float:
    v = float(v)
    if not 0.0 < v < 1.0:
        raise ValueError(f"inner_cuts_xc: x/c values must be in (0, 1), got {v}")
    return v


# ---------------------------------------------------------------------------
# WingConfig
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WingConfig:
    """All Wing construction parameters, validated and normalised on creation.

    Exactly one of *airfoil* or *airfoil_distribution* must be provided.

    Parameters
    ----------
    span : float
        Semi-span in metres (must be > 0).
    n_ribs : int or None
        Number of evenly-spaced rib stations root to tip (must be >= 2).
        Optional when *rib_stations* is given (then it must match).
    rib_stations : list[float] or None
        Explicit spanwise rib positions (m), strictly increasing, within
        ``[0, span]``.  ``None`` → ``n_ribs`` evenly spaced ribs.
    spar_positions : list[float]
        Chordwise spar positions as fractions of chord, all in (0, 1),
        sorted ascending.
    stringer_positions : list[float]
        Chordwise stringer positions as fractions of chord, all in (0, 1).
    chord_distribution, offset_distribution, twist_distribution, elevation_distribution : tuple[list[float], list[float]]
        ``(y_stations, values)`` pairs (twist in radians).  The stations must
        cover ``[0, span]``.
    airfoil : Airfoil or spec or None
        Constant airfoil used at every station.  Any spec accepted by
        :func:`~perfilador.airfoil.airfoil_from_spec` (NACA code, ``.dat``
        path, ``{"type": "cst", ...}``…) is converted to an :class:`Airfoil`.
    airfoil_distribution : dict[float, Airfoil or spec] or None
        ``{y_station: airfoil}`` for spanwise-interpolated profiles.  NACA
        4-digit stations interpolate their parameters; any other mix blends
        the surface coordinates linearly.  Stations must cover ``[0, span]``.
    n_skin_points : int
        Requested discretisation points per airfoil surface side (>= 4).
    point_spacing : str
        ``"uniform"`` or ``"cosine"`` (LE/TE clustering).
    min_point_spacing : float or None
        Minimum physical distance between profile points in metres.
    wall_thickness : list[float] or dict[float, list[float]] or None
        Hollow-rib wall thickness per section. List = constant along span;
        dict = interpolated.
    inner_cuts : list[tuple[int, int]] or dict[int, list[tuple[int, int]]] or None
        Local-index pairs that split rib sections into sub-sections.  A list
        applies to every rib; a dict maps rib index → pairs.
    inner_cuts_xc : list[tuple[float, float]] or dict[int, list[...]] or None
        Inner cuts defined in chord fractions ``(x/c on the upper surface,
        x/c on the lower surface)`` instead of profile indices, so they do
        not move when the discretisation changes.  Mutually exclusive with
        *inner_cuts*.
    exact_structure_stations : bool
        Insert the spar, stringer and x/c-cut positions into the chordwise
        stations so the structure lands exactly on profile nodes (instead
        of snapping to the nearest one).  Nearby stations closer than
        ``min_point_spacing`` are removed.  Default ``False`` (legacy).
    cut_wall_thickness : list[float] or dict[float, list[float]] or None
        Wall thickness for cut sub-sections.
    wall_thickness_kind, cut_wall_thickness_kind : str
        Scipy interpolation kind for the spanwise thickness interpolation.
    fea_properties : FEAProperties or dict or None
        Material and section properties for BDF export.
    """

    # --- Required --------------------------------------------------------
    span:                   float
    spar_positions:         list[float]
    stringer_positions:     list[float]
    chord_distribution:     tuple[list[float], list[float]]
    offset_distribution:    tuple[list[float], list[float]]
    twist_distribution:     tuple[list[float], list[float]]
    elevation_distribution: tuple[list[float], list[float]]

    # --- Optional --------------------------------------------------------
    n_ribs:                 int | None = None
    rib_stations:           list[float] | None = None
    airfoil:                Airfoil | None = None
    airfoil_distribution:   dict[float, Airfoil] | None = None
    n_skin_points:          int = 100
    point_spacing:          str = "uniform"
    min_point_spacing:      float | None = 0.005
    wall_thickness:         list[float] | dict[float, list[float]] | None = None
    inner_cuts:             list[tuple[int, int]] | dict[int, list[tuple[int, int]]] | None = None
    inner_cuts_xc:          list[tuple[float, float]] | dict[int, list[tuple[float, float]]] | None = None
    exact_structure_stations: bool = False
    cut_wall_thickness:     list[float] | dict[float, list[float]] | None = None
    wall_thickness_kind:    str = "linear"
    cut_wall_thickness_kind: str = "linear"
    fea_properties:         FEAProperties | None = None

    # ------------------------------------------------------------------
    # Validation + normalisation
    # ------------------------------------------------------------------

    def _set(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)

    def __post_init__(self) -> None:
        # --- scalar geometry ---
        self._set("span", float(self.span))
        if self.span <= 0:
            raise ValueError(f"span must be > 0, got {self.span!r}")
        if self.rib_stations is not None:
            stations = _floats(self.rib_stations)
            if len(stations) < 2:
                raise ValueError("rib_stations needs at least 2 stations")
            if any(b <= a for a, b in zip(stations, stations[1:])):
                raise ValueError(f"rib_stations must be strictly increasing, got {stations}")
            if stations[0] < 0.0 or stations[-1] > self.span:
                raise ValueError(
                    f"rib_stations must lie within [0, span={self.span}], got {stations}"
                )
            if self.n_ribs is not None and int(self.n_ribs) != len(stations):
                raise ValueError(
                    f"n_ribs={self.n_ribs} does not match len(rib_stations)={len(stations)}"
                )
            self._set("rib_stations", stations)
            self._set("n_ribs", len(stations))
        if self.n_ribs is None:
            raise ValueError("Provide n_ribs= or rib_stations=")
        if int(self.n_ribs) != self.n_ribs:
            raise ValueError(f"n_ribs must be an integer, got {self.n_ribs!r}")
        self._set("n_ribs", int(self.n_ribs))
        if self.n_ribs < 2:
            raise ValueError(f"n_ribs must be >= 2, got {self.n_ribs!r}")

        # --- spar positions ---
        self._set("spar_positions", _floats(self.spar_positions))
        if not self.spar_positions:
            raise ValueError("spar_positions must not be empty")
        bad_sp = [x for x in self.spar_positions if not (0 < x < 1)]
        if bad_sp:
            raise ValueError(
                f"All spar_positions must be strictly in (0, 1); "
                f"invalid values: {bad_sp}"
            )
        if self.spar_positions != sorted(self.spar_positions):
            raise ValueError(
                f"spar_positions must be sorted ascending; "
                f"got {self.spar_positions}"
            )

        # --- stringer positions ---
        self._set("stringer_positions", _floats(self.stringer_positions))
        bad_st = [x for x in self.stringer_positions if not (0 < x < 1)]
        if bad_st:
            raise ValueError(
                f"All stringer_positions must be strictly in (0, 1); "
                f"invalid values: {bad_st}"
            )

        # --- spanwise distributions ---
        for name in _DISTRIBUTIONS:
            value = getattr(self, name)
            try:
                ys, vals = value
            except (TypeError, ValueError):
                raise ValueError(
                    f"{name} must be a (y_stations, values) pair, got {value!r}"
                ) from None
            ys, vals = _floats(ys), _floats(vals)
            if len(ys) != len(vals) or len(ys) < 2:
                raise ValueError(
                    f"{name}: y_stations and values must have the same "
                    f"length (>= 2), got {len(ys)} and {len(vals)}"
                )
            if min(ys) > 0.0 or max(ys) < self.span:
                raise ValueError(
                    f"{name}: y_stations must cover [0, span={self.span}], "
                    f"got [{min(ys)}, {max(ys)}]"
                )
            self._set(name, (ys, vals))

        # --- airfoil: exactly one source ---
        if self.airfoil is None and self.airfoil_distribution is None:
            raise ValueError(
                "Provide either airfoil= (single airfoil) "
                "or airfoil_distribution= (dict of span positions → airfoils)"
            )
        if self.airfoil is not None and self.airfoil_distribution is not None:
            raise ValueError(
                "Provide airfoil= or airfoil_distribution=, not both"
            )
        if self.airfoil is not None:
            self._set("airfoil", airfoil_from_spec(self.airfoil))
        if self.airfoil_distribution is not None:
            dist = {float(k): airfoil_from_spec(v)
                    for k, v in self.airfoil_distribution.items()}
            if len(dist) < 2:
                raise ValueError("airfoil_distribution needs at least 2 stations")
            if min(dist) > 0.0 or max(dist) < self.span:
                raise ValueError(
                    f"airfoil_distribution stations must cover [0, span={self.span}], "
                    f"got [{min(dist)}, {max(dist)}]"
                )
            self._set("airfoil_distribution", dict(sorted(dist.items())))

        # --- discretisation ---
        self._set("n_skin_points", int(self.n_skin_points))
        if self.n_skin_points < 4:
            raise ValueError(
                f"n_skin_points must be >= 4, got {self.n_skin_points!r}"
            )
        if self.point_spacing not in _VALID_SPACING:
            raise ValueError(
                f"point_spacing must be one of {sorted(_VALID_SPACING)}, "
                f"got {self.point_spacing!r}"
            )
        if self.min_point_spacing is not None:
            self._set("min_point_spacing", float(self.min_point_spacing))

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

        # --- wall thicknesses (one value per section) ---
        n_sections = self.n_sections
        self._set("wall_thickness",
                  _thickness(self.wall_thickness, n_sections, "wall_thickness"))
        self._set("cut_wall_thickness",
                  _thickness(self.cut_wall_thickness, n_sections, "cut_wall_thickness"))

        # --- inner cuts (profile indices or chord fractions) ---
        if self.inner_cuts is not None and self.inner_cuts_xc is not None:
            raise ValueError("Provide inner_cuts= or inner_cuts_xc=, not both")
        for name, conv in (("inner_cuts", int), ("inner_cuts_xc", _xc)):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, dict):
                cuts = {}
                for k, pairs in value.items():
                    rib = int(k)
                    if not 0 <= rib < self.n_ribs:
                        raise ValueError(
                            f"{name}: rib index {rib} out of range "
                            f"[0, {self.n_ribs - 1}]"
                        )
                    cuts[rib] = _pairs(pairs, f"[{rib}]", name, conv)
                self._set(name, dict(sorted(cuts.items())))
            else:
                self._set(name, _pairs(value, "", name, conv))
        self._set("exact_structure_stations", bool(self.exact_structure_stations))

        if (self.inner_cuts or self.inner_cuts_xc) and self.wall_thickness is not None:
            # Cut sub-sections replace the standard sections, so the
            # per-section cavity would silently be dropped on cut ribs.
            raise ValueError(
                "'wall_thickness' cannot be combined with 'inner_cuts'.  "
                "Use 'cut_wall_thickness' to hollow the cut sub-sections."
            )

        # --- FEA properties ---
        if isinstance(self.fea_properties, dict):
            self._set("fea_properties", FEAProperties.from_dict(self.fea_properties))

    # ------------------------------------------------------------------
    # Derived values
    # ------------------------------------------------------------------

    @property
    def n_sections(self) -> int:
        """Number of chordwise sections (LE, boxes…, TE) = n_spars + 1."""
        return len(self.spar_positions) + 1

    def rib_positions(self) -> list[float]:
        """Spanwise position of every rib (explicit stations or even spacing)."""
        if self.rib_stations is not None:
            return list(self.rib_stations)
        return [float(y) for y in np.linspace(0.0, self.span, self.n_ribs)]

    def _per_rib(self, value) -> dict[int, list[tuple]]:
        if value is None:
            return {}
        if isinstance(value, dict):
            return {k: list(v) for k, v in value.items()}
        return {i: list(value) for i in range(self.n_ribs)}

    def inner_cuts_per_rib(self) -> dict[int, list[tuple[int, int]]]:
        """``inner_cuts`` expanded to ``{rib_index: pairs}`` (empty if none)."""
        return self._per_rib(self.inner_cuts)

    def inner_cuts_xc_per_rib(self) -> dict[int, list[tuple[float, float]]]:
        """``inner_cuts_xc`` expanded to ``{rib_index: (x_upper, x_lower)}``."""
        return self._per_rib(self.inner_cuts_xc)

    def structure_xc(self) -> list[float]:
        """Chord fractions that :attr:`exact_structure_stations` inserts."""
        xs = set(self.spar_positions) | set(self.stringer_positions)
        for pairs in self.inner_cuts_xc_per_rib().values():
            for xu, xl in pairs:
                xs.update((xu, xl))
        return sorted(xs)

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Return a JSON-serialisable dict (see :meth:`from_dict`)."""

        def _dist(t: tuple) -> dict:
            return {"y": list(t[0]), "values": list(t[1])}

        def _str_keys(d):
            if isinstance(d, dict):
                return {repr(float(k)): v for k, v in d.items()}
            return d

        def _cuts(ic):
            if ic is None:
                return None
            if isinstance(ic, list):
                return [list(pair) for pair in ic]
            return {str(k): [list(pair) for pair in pairs] for k, pairs in ic.items()}

        return {
            "schema_version":         SCHEMA_VERSION,
            "span":                   self.span,
            "n_ribs":                 self.n_ribs,
            "rib_stations":           None if self.rib_stations is None
                                      else list(self.rib_stations),
            "spar_positions":         list(self.spar_positions),
            "stringer_positions":     list(self.stringer_positions),
            "chord_distribution":     _dist(self.chord_distribution),
            "offset_distribution":    _dist(self.offset_distribution),
            "twist_distribution":     _dist(self.twist_distribution),
            "elevation_distribution": _dist(self.elevation_distribution),
            "airfoil":                self.airfoil.to_spec() if self.airfoil else None,
            "airfoil_distribution":   None if self.airfoil_distribution is None else {
                repr(k): a.to_spec() for k, a in self.airfoil_distribution.items()},
            "n_skin_points":          self.n_skin_points,
            "point_spacing":          self.point_spacing,
            "min_point_spacing":      self.min_point_spacing,
            "wall_thickness":         _str_keys(self.wall_thickness),
            "inner_cuts":             _cuts(self.inner_cuts),
            "inner_cuts_xc":          _cuts(self.inner_cuts_xc),
            "exact_structure_stations": self.exact_structure_stations,
            "cut_wall_thickness":     _str_keys(self.cut_wall_thickness),
            "wall_thickness_kind":    self.wall_thickness_kind,
            "cut_wall_thickness_kind": self.cut_wall_thickness_kind,
            "fea_properties":         self.fea_properties.to_dict()
                                      if self.fea_properties is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WingConfig":
        """Build a config from a dict produced by :meth:`to_dict` (any
        supported ``schema_version``; dicts without it are version 0)."""
        d = dict(d)
        version = d.pop("schema_version", 0)
        if not isinstance(version, int) or version > SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported wing schema_version {version!r} "
                f"(this perfilador supports <= {SCHEMA_VERSION})"
            )
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise ValueError(f"Unknown wing parameter(s) in dict: {unknown}")

        # v0 and v1 share the same layout; future migrations go here.
        kwargs = d
        for name in _DISTRIBUTIONS:
            if name in kwargs and isinstance(kwargs[name], dict):
                kwargs[name] = (kwargs[name]["y"], kwargs[name]["values"])
        return cls(**kwargs)
