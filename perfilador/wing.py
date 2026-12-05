from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
from typing import Literal

import numpy as np
from scipy.interpolate import interp1d

from .airfoil import Airfoil, BlendedAirfoil, NACAAirfoil
from .fea_props import FEAProperties
from .id_manager import IDManager, IDScheme
from .rib import Rib
from .wing_config import WingConfig


@dataclasses.dataclass
class EntitySummary:
    """Count of every Nastran/Patran entity generated for a wing."""

    n_ribs: int
    n_spars: int
    n_stringers: int
    n_skin_points: int

    # Per-rib entities (totals across all ribs)
    grid_points: int
    rib_curves: int
    rib_surfaces: int

    # Spanwise entities (between consecutive ribs)
    spar_lines: int
    stringer_lines: int
    spar_panel_surfaces: int
    skin_panel_surfaces: int

    # Cavity contour grids of hollow sections and hollow cut sub-sections
    inner_grid_points: int = 0

    @property
    def total_points(self) -> int:
        return self.grid_points + self.inner_grid_points

    @property
    def total_lines(self) -> int:
        return self.spar_lines + self.stringer_lines

    @property
    def total_surfaces(self) -> int:
        return self.rib_surfaces + self.spar_panel_surfaces + self.skin_panel_surfaces

    @property
    def total_entities(self) -> int:
        return self.total_points + self.total_lines + self.total_surfaces

    def __str__(self) -> str:
        pairs = self.n_ribs - 1
        w = 8  # column width
        sep = "-" * 50
        lines = [
            f"{'  Entity summary  ':=^50}",
            f"  Ribs: {self.n_ribs}  |  Spars: {self.n_spars}  |"
            f"  Stringers: {self.n_stringers}  |  Skin pts: {self.n_skin_points}",
            sep,
            f"  {'Grid points':<28} {self.grid_points:>{w},}",
            f"  {'Inner grid points':<28} {self.inner_grid_points:>{w},}",
            f"  {'Rib curves (PWL, aux.)':<28} {self.rib_curves:>{w},}",
            f"  {'Rib trimmed surfaces':<28} {self.rib_surfaces:>{w},}",
            sep,
            f"  Spanwise segments ({pairs} bay{'s' if pairs != 1 else ''}):",
            f"  {'Spar lines':<28} {self.spar_lines:>{w},}",
            f"  {'Stringer lines':<28} {self.stringer_lines:>{w},}",
            f"  {'Spar panel surfaces':<28} {self.spar_panel_surfaces:>{w},}",
            f"  {'Skin panel surfaces':<28} {self.skin_panel_surfaces:>{w},}",
            sep,
            f"  {'Total points':<28} {self.total_points:>{w},}",
            f"  {'Total lines':<28} {self.total_lines:>{w},}",
            f"  {'Total surfaces':<28} {self.total_surfaces:>{w},}",
            sep,
            f"  {'TOTAL entities':<28} {self.total_entities:>{w},}",
        ]
        return "\n".join(lines)


class Wing:
    """Parametric wing defined by spanwise distributions.

    All parameters live in a :class:`~perfilador.wing_config.WingConfig`
    (validated, immutable, serialisable).  A ``Wing`` can be built either
    from a config or from the same keyword arguments::

        Wing(cfg)                       # from a WingConfig
        Wing(span=35.0, n_ribs=10, ...) # kwargs → WingConfig(**kwargs)

    See :class:`WingConfig` for the description of every parameter.  The
    geometry (ribs, IDs) is built once in the constructor; to change a
    parameter build a new wing, e.g.
    ``Wing(dataclasses.replace(wing.config, n_ribs=12))``.
    """

    def __init__(self, config: WingConfig | None = None, /, **kwargs) -> None:
        if config is None:
            config = WingConfig(**kwargs)
        elif kwargs:
            raise TypeError(
                "Pass either a WingConfig or keyword parameters, not both "
                f"(got extra {sorted(kwargs)})"
            )
        elif not isinstance(config, WingConfig):
            raise TypeError(
                f"config must be a WingConfig, got {type(config).__name__}"
            )
        self._config = config
        cfg = config
        n_sections = cfg.n_sections

        # Wall thickness: list → constant, dict → interpolated along span
        self._wt_const, self._wt_interps = self._thickness_interps(
            cfg.wall_thickness, cfg.wall_thickness_kind, n_sections
        )
        self._cwt_const, self._cwt_interps = self._thickness_interps(
            cfg.cut_wall_thickness, cfg.cut_wall_thickness_kind, n_sections
        )

        # Airfoil distribution along the span
        self._airfoil_const = cfg.airfoil
        self._airfoil_interp = None
        self._airfoil_stations: list[tuple[float, Airfoil]] = []
        if cfg.airfoil is None:
            stations = list(cfg.airfoil_distribution.items())
            if all(isinstance(a, NACAAirfoil) for _, a in stations):
                # NACA 4-digit everywhere: interpolate the NACA parameters
                y_stations = [y for y, _ in stations]
                self._airfoil_interp = {
                    "m": interp1d(y_stations, [a.max_camber for _, a in stations]),
                    "p": interp1d(y_stations, [a.camber_position for _, a in stations]),
                    "t": interp1d(y_stations, [a.thickness for _, a in stations]),
                }
            else:
                # Mixed / generic airfoils: blend surface coordinates
                self._airfoil_stations = stations

        # Spanwise interpolation functions (instance-owned, not class-level)
        self.chord_at = interp1d(*cfg.chord_distribution)
        self.offset_at = interp1d(*cfg.offset_distribution)
        self.twist_at = interp1d(*cfg.twist_distribution)
        self.elevation_at = interp1d(*cfg.elevation_distribution)

        # Build chordwise stations and enforce Patran min-spacing
        x_stations = self._build_x_stations(cfg.n_skin_points, cfg.point_spacing)
        rib_ys = np.asarray(cfg.rib_positions())
        min_dx = 0.0
        if cfg.min_point_spacing is not None:
            min_chord = float(np.min([self.chord_at(y) for y in rib_ys]))
            min_dx = cfg.min_point_spacing / min_chord
            x_stations = self._filter_min_spacing(
                x_stations, min_chord, cfg.min_point_spacing
            )
        if cfg.exact_structure_stations:
            x_stations = self._insert_stations(x_stations, cfg.structure_xc(), min_dx)
        self._x_stations = x_stations
        self._n_skin_points = len(x_stations)

        # Inner cuts as local profile-index pairs per rib
        if cfg.inner_cuts_xc is not None:
            cuts = {
                i: [self._xc_to_local(xu, xl) for xu, xl in pairs]
                for i, pairs in cfg.inner_cuts_xc_per_rib().items()
            }
        else:
            cuts = cfg.inner_cuts_per_rib()

        # ID allocation (uses effective n_skin_points after filtering)
        has_inner = (
            cfg.wall_thickness is not None or cfg.cut_wall_thickness is not None
        )
        self._id_manager = IDManager(
            cfg.n_ribs, self._n_skin_points, len(cfg.spar_positions),
            has_inner=has_inner,
            n_cuts_per_rib=max((len(v) for v in cuts.values()), default=0),
        )

        # Build ribs
        stringer_positions = np.asarray(cfg.stringer_positions)
        self.ribs: list[Rib] = []
        for i, y in enumerate(rib_ys):
            y = float(y)
            self.ribs.append(
                Rib(
                    span_position=y,
                    airfoil=self.airfoil_at(y),
                    chord=float(self.chord_at(y)),
                    offset=float(self.offset_at(y)),
                    twist=float(self.twist_at(y)),
                    elevation=float(self.elevation_at(y)),
                    spar_positions=cfg.spar_positions,
                    stringer_positions=stringer_positions,
                    ids=self._id_manager.allocate_rib(),
                    x_stations=x_stations,
                    wall_thickness=self.wall_thickness_at(y),
                    cut_pairs=cuts.get(i) or None,
                    cut_wall_thickness=self.cut_wall_thickness_at(y),
                )
            )

        logging.debug("Wing entity summary:\n%s", self.summary())

    @staticmethod
    def _thickness_interps(value, kind: str, n_sections: int):
        """Return ``(constant_list, None)`` or ``(None, [interp per section])``."""
        if isinstance(value, dict):
            y_stations = list(value.keys())
            thicknesses = list(value.values())
            return None, [
                interp1d(y_stations, [t[i] for t in thicknesses], kind=kind)
                for i in range(n_sections)
            ]
        return value, None

    # ------------------------------------------------------------------
    # Read-only views of the configuration
    # ------------------------------------------------------------------

    @property
    def config(self) -> WingConfig:
        """The (immutable) configuration this wing was built from."""
        return self._config

    @property
    def span(self) -> float:
        return self._config.span

    @property
    def n_ribs(self) -> int:
        return self._config.n_ribs

    @property
    def spar_positions(self) -> list[float]:
        return list(self._config.spar_positions)

    @property
    def stringer_positions(self) -> np.ndarray:
        return np.asarray(self._config.stringer_positions)

    @property
    def point_spacing(self) -> str:
        return self._config.point_spacing

    @property
    def min_point_spacing(self) -> float | None:
        return self._config.min_point_spacing

    @property
    def fea_properties(self) -> FEAProperties | None:
        return self._config.fea_properties

    @property
    def n_skin_points(self) -> int:
        """Effective points per surface side (after ``min_point_spacing``
        filtering; may be lower than ``config.n_skin_points``)."""
        return self._n_skin_points

    @staticmethod
    def _build_x_stations(n_points: int, spacing: str) -> np.ndarray:
        if spacing == "cosine":
            return 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, n_points)))
        if spacing == "uniform":
            return np.linspace(0, 1, n_points)
        raise ValueError(f"Unknown point_spacing {spacing!r}")

    @staticmethod
    def _filter_min_spacing(
        x_stations: np.ndarray, min_chord: float, min_spacing: float = 0.005
    ) -> np.ndarray:
        """Remove stations whose physical spacing would be < *min_spacing*."""
        min_dx = min_spacing / min_chord  # normalized threshold
        kept = [x_stations[0]]
        for x in x_stations[1:]:
            if x - kept[-1] >= min_dx:
                kept.append(x)
        # Always keep trailing edge
        if kept[-1] < x_stations[-1]:
            if x_stations[-1] - kept[-1] < min_dx:
                kept[-1] = x_stations[-1]
            else:
                kept.append(x_stations[-1])
        return np.array(kept)

    @staticmethod
    def _insert_stations(
        x_stations: np.ndarray, positions: list[float], min_dx: float
    ) -> np.ndarray:
        """Insert *positions* into *x_stations*, dropping interior stations
        closer than *min_dx* to an inserted one (LE / TE are always kept)."""
        pos = np.asarray(sorted(set(positions)), dtype=float)
        if pos.size == 0:
            return x_stations
        tol = max(min_dx, 1e-9)
        keep = [
            x for i, x in enumerate(x_stations)
            if i in (0, len(x_stations) - 1) or np.min(np.abs(pos - x)) >= tol
        ]
        return np.unique(np.concatenate([keep, pos]))

    def _xc_to_local(self, x_upper: float, x_lower: float) -> tuple[int, int]:
        """Local profile indices of the stations nearest to an x/c cut.

        Upper station ``k`` is local index ``k``; lower station ``m`` is
        local index ``2n - 2 - m`` (lower surface runs TE → LE).
        """
        xs = self._x_stations
        n = len(xs)
        k = int(np.argmin(np.abs(xs - x_upper)))
        m = int(np.argmin(np.abs(xs - x_lower)))
        if m == 0:
            m = 1  # station 0 is the LE, shared with the upper surface
        if m == n - 1:
            return k, n - 1  # TE point is shared as well
        return k, 2 * n - 2 - m

    # ------------------------------------------------------------------
    # JSON serialisation (delegates to WingConfig)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """JSON-serialisable dict of the wing parameters
        (``self.config.to_dict()``)."""
        return self._config.to_dict()

    @classmethod
    def from_dict(cls, d: dict) -> "Wing":
        """Create a :class:`Wing` from a dict produced by :meth:`to_dict`."""
        return cls(WingConfig.from_dict(d))

    def to_json(self, path) -> None:
        """Serialise the wing parameters to a JSON file."""
        with open(pathlib.Path(path), "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def from_json(cls, path) -> "Wing":
        """Load a :class:`Wing` from a JSON file produced by :meth:`to_json`."""
        with open(pathlib.Path(path), encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    @classmethod
    def from_demos(cls, name: str, path=None) -> "Wing":
        """Load a named demo wing from the unified ``wing_demos.json`` file.

        Parameters
        ----------
        name : str
            Key within the demos file (e.g. ``"wing_const"``, ``"wing_hollow"``).
        path : str or Path or None
            Path to the unified demos JSON.  Defaults to
            ``configs/wing_demos.json`` relative to the repository root.

        Raises
        ------
        KeyError
            If *name* is not found in the demos file.
        """
        if path is None:
            path = pathlib.Path(__file__).parent.parent / "configs" / "wing_demos.json"
        with open(pathlib.Path(path), encoding="utf-8") as fh:
            demos = json.load(fh)
        if name not in demos:
            raise KeyError(
                f"Wing '{name}' not found in {path}. "
                f"Available: {sorted(demos)}"
            )
        return cls.from_dict(demos[name])

    @classmethod
    def from_config(cls, cfg: WingConfig) -> "Wing":
        """Create a :class:`Wing` from a :class:`WingConfig` (same as ``Wing(cfg)``)."""
        return cls(cfg)

    def wall_thickness_at(self, y: float) -> list[float] | None:
        """Return the wall thickness per section at spanwise station *y*.

        Returns ``None`` for solid ribs, a constant list if a ``list`` was
        provided for *wall_thickness*, or an interpolated list if a ``dict``
        was provided.
        """
        if self._wt_interps is not None:
            return [float(interp(y)) for interp in self._wt_interps]
        return self._wt_const  # may be None (solid) or a constant list

    def cut_wall_thickness_at(self, y: float) -> list[float] | None:
        """Return the cut wall thickness per section at spanwise station *y*.

        Returns ``None`` for solid cut sections, a constant list if a ``list``
        was provided for *cut_wall_thickness*, or an interpolated list if a
        ``dict`` was provided.
        """
        if self._cwt_interps is not None:
            return [float(interp(y)) for interp in self._cwt_interps]
        return self._cwt_const  # may be None or a constant list

    def airfoil_at(self, y: float) -> Airfoil:
        """Return the airfoil at spanwise station *y*.

        * single airfoil → returned for every station;
        * NACA 4-digit distribution → NACA parameters interpolated
          (``NACAAirfoil.from_params``);
        * any other distribution → :class:`BlendedAirfoil` of the two
          neighbouring stations (the station airfoil itself at a station).
        """
        if self._airfoil_const is not None:
            return self._airfoil_const
        if self._airfoil_interp is not None:
            interp = self._airfoil_interp
            return NACAAirfoil.from_params(
                max_camber=float(interp["m"](y)),
                camber_position=float(interp["p"](y)),
                thickness=float(interp["t"](y)),
            )
        stations = self._airfoil_stations
        ys = [s for s, _ in stations]
        if not ys[0] <= y <= ys[-1]:
            raise ValueError(f"y={y} outside the airfoil_distribution range")
        k = int(np.searchsorted(ys, y, side="right")) - 1
        k = min(k, len(ys) - 2)
        (y0, a0), (y1, a1) = stations[k], stations[k + 1]
        t = (y - y0) / (y1 - y0)
        if t <= 1e-12:
            return a0
        if t >= 1.0 - 1e-12:
            return a1
        return BlendedAirfoil(a0, a1, t)

    @property
    def id_scheme(self) -> IDScheme:
        return self._id_manager.scheme

    @staticmethod
    def max_skin_points(
        n_ribs: int,
        n_spars: int,
        n_stringers: int,
        max_entities: int = 10_000,
        min_skin_points: int = 10,
    ) -> int:
        """Compute the largest ``n_skin_points`` that stays within a budget.

        The total entity count is linear in *n_skin_points*::

            total = (2*n_sp - 2)*(n_ribs + n_ribs-1)  [grids + skin panels]
                  + fixed overhead                      [rib surfs,
                                                         stringer lines,
                                                         spar panels]

        This method solves for ``n_sp`` analytically.  The count matches
        :meth:`summary` for solid ribs without inner cuts.  Cavity grids of
        hollow ribs are not included, and ``min_point_spacing`` filtering
        can only lower the final count.

        Parameters
        ----------
        n_ribs, n_spars, n_stringers : int
            Structural layout (these are fixed design choices).
        max_entities : int
            Upper bound on total entities (default 10 000).
        min_skin_points : int
            Returned value is clamped to at least this (default 10).

        Returns
        -------
        int
            Recommended ``n_skin_points``.
        """
        R = n_ribs
        P = R - 1  # consecutive-rib pairs

        # Fixed overhead (independent of n_skin_points)
        fixed = (
            (n_spars + 1) * R               # rib trimmed surfaces (curves are aux.)
            + 2 * n_stringers * P            # stringer lines (upper + lower)
            + n_spars * P                    # spar panel surfaces
        )

        # n_sp-dependent coefficient: total_variable = (2*n_sp - 2) * coeff
        coeff = R + P  # grids contribute R, skin panels contribute P

        budget = max_entities - fixed
        if budget <= 0:
            return min_skin_points

        # (2*n_sp - 2) <= budget / coeff  =>  n_sp <= budget / (2*coeff) + 1
        n_sp = int(budget / (2 * coeff) + 1)
        return max(n_sp, min_skin_points)

    @staticmethod
    def section_map_plot(
        airfoil: Airfoil,
        spar_positions: list[float],
        stringer_positions,
        n_skin_points: int = 100,
        point_spacing: Literal["uniform", "cosine"] = "cosine",
        ax=None,
    ):
        """Plot the airfoil profile with section colour-coding and local index labels.

        Builds a flat reference rib (chord=1, no twist/sweep/dihedral) and
        shows which local profile indices belong to each standard section
        (LE, Box, TE).  Use this to choose ``inner_cuts`` index pairs without
        having to build a full :class:`Wing`.

        Parameters
        ----------
        airfoil : Airfoil
        spar_positions : list[float]
            Chordwise spar locations (0–1).
        stringer_positions : array-like
            Chordwise stringer locations (0–1).
        n_skin_points : int
            Points per surface side (default 100).
        point_spacing : "uniform" or "cosine"
        ax : matplotlib Axes or None
            If *None* a new figure is created and returned.

        Returns
        -------
        matplotlib.figure.Figure
        """
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D

        # Build a flat reference rib (chord=1, no twist/offset/elevation)
        _id_mgr = IDManager(1, n_skin_points, len(spar_positions))
        _rib_ids = _id_mgr.allocate_rib()
        rib = Rib(
            span_position=0.0,
            airfoil=airfoil,
            chord=1.0,
            offset=0.0,
            twist=0.0,
            elevation=0.0,
            spar_positions=spar_positions,
            stringer_positions=np.asarray(stringer_positions),
            ids=_rib_ids,
            n_skin_points=n_skin_points,
            point_spacing=point_spacing,
        )

        px, py = rib.unique_profile()
        n_spars = len(spar_positions)
        loops = rib.section_loops(cuts=False)
        sec_names = list(loops)
        # Adjacent loops share the spar points; a spar point belongs to the
        # section on its LE side (first loop that lists it), as in
        # Rib._apply_cuts, so show it only there.
        sec_indices, seen = [], set()
        for ls in loops.values():
            own = [i for i in ls[0] if i not in seen]
            seen.update(own)
            sec_indices.append(own)

        sec_colors = ["#2196F3", "#4CAF50", "#FF5722", "#9C27B0", "#FF9800"]

        if ax is None:
            fig, ax = plt.subplots(figsize=(14, 5))
        else:
            fig = ax.figure

        # Thin profile outline
        ax.plot(
            np.append(px, px[0]), np.append(py, py[0]),
            color="lightgray", lw=0.8, zorder=1,
        )

        # Scatter and annotate each section
        for sec_name, idx_list, color in zip(sec_names, sec_indices, sec_colors):
            xs = px[np.array(idx_list)]
            ys = py[np.array(idx_list)]
            ax.scatter(xs, ys, color=color, s=25, zorder=3)
            for i in idx_list:
                ax.annotate(
                    str(i), (px[i], py[i]),
                    fontsize=6, color=color,
                    ha="center", va="bottom",
                    xytext=(0, 4), textcoords="offset points",
                )

        # Spar vertical reference lines
        for sp_x in spar_positions:
            ax.axvline(sp_x, color="dimgray", ls="--", lw=0.8, alpha=0.6)

        # Stringer vertical reference lines
        str_arr = np.asarray(stringer_positions)
        if str_arr.size:
            for st_x in str_arr:
                ax.axvline(st_x, color="darkorange", ls=":", lw=0.8, alpha=0.6)

        # Legend
        legend_handles = [
            Line2D(
                [0], [0], marker="o", color="w",
                markerfacecolor=c, markersize=7, label=name,
            )
            for name, c in zip(sec_names, sec_colors)
        ]
        legend_handles.append(
            Line2D([0], [0], color="dimgray", ls="--", lw=0.8, label="Spar")
        )
        if str_arr.size:
            legend_handles.append(
                Line2D([0], [0], color="darkorange", ls=":", lw=0.8, label="Stringer")
            )
        ax.legend(handles=legend_handles, loc="upper right", fontsize=8)

        designation = getattr(airfoil, "designation", "")
        ax.set_aspect("equal")
        ax.set_xlabel("x/c")
        ax.set_ylabel("y/c")
        ax.set_title(
            f"Section map — NACA {designation} | {n_spars} spar(s) | "
            f"{n_skin_points} pts ({point_spacing})"
        )
        ax.grid(True, alpha=0.3)
        return fig

    def summary(self) -> EntitySummary:
        """Count the Patran entities that :func:`save_ses` writes for this wing.

        Counts are taken from the built ribs (:meth:`Rib.section_loops`), so
        hollow sections, inner cuts and the ``min_point_spacing`` filter are
        all reflected.
        """
        n_spars = len(self.spar_positions)
        n_stringers = len(self.stringer_positions)
        pairs = self.n_ribs - 1  # consecutive-rib pairs

        grid_points = inner_grid_points = rib_curves = rib_surfaces = 0
        for rib in self.ribs:
            grid_points += len(rib.unique_profile()[0])
            n_regions = sum(len(v) for v in rib.section_loops().values())
            inner = [p for p in rib.section_inner_profiles() if p is not None]
            # One trimmed surface per region, bounded by one outer PWL call
            # plus one inner PWL call per cavity.
            rib_surfaces += n_regions
            rib_curves += n_regions + len(inner)
            inner_grid_points += sum(len(p[0]) - 1 for p in inner)

        # Skin panels: one per unique profile segment of the closed contour
        n_unique = len(self.ribs[0].unique_profile()[0])

        return EntitySummary(
            n_ribs=self.n_ribs,
            n_spars=n_spars,
            n_stringers=n_stringers,
            n_skin_points=self.n_skin_points,
            grid_points=grid_points,
            rib_curves=rib_curves,
            rib_surfaces=rib_surfaces,
            spar_lines=0,  # spar webs are exported as panels, not lines
            stringer_lines=2 * n_stringers * pairs,  # upper + lower per bay
            spar_panel_surfaces=n_spars * pairs,
            skin_panel_surfaces=n_unique * pairs,
            inner_grid_points=inner_grid_points,
        )
