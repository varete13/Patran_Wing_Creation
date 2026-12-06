"""Load and boundary-condition definitions for static analysis.

Everything here is solver-agnostic: loads are turned into nodal forces and
inertia loads on the neutral :class:`~perfilador.fem.model.FEModel`, and the
deck writer (:mod:`perfilador.analysis.sol101`) emits standard Nastran cards
(``FORCE``, ``GRAV``, ``LOAD``, ``SPC1``) understood by MSC, Simcenter and
MYSTRAN alike.

Axes of the model: ``x`` chordwise, ``y`` vertical (thickness direction),
``z`` spanwise (the wing's ``y`` stations become the node ``z``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Sequence

import numpy as np

if TYPE_CHECKING:
    from ..fem.model import FEModel
    from ..wing import Wing

G0 = 9.80665


@dataclass
class SpanwiseLift:
    """Aerodynamic lift on one half wing, applied as skin pressure.

    Parameters
    ----------
    total : float
        Lift on the modelled half wing [N].
    distribution : "elliptic" | "uniform" | (y_list, value_list)
        Spanwise shape of the lift per unit span; a tabulated shape is
        interpolated linearly (only its shape matters, it is rescaled to
        *total*).
    upper_fraction : float
        Share of the lift carried by the upper skin (suction side); the rest
        acts on the lower skin.
    chordwise : "uniform" | "triangular"
        Chordwise shape of the pressure.  ``"uniform"`` puts the centre of
        pressure at mid-chord; ``"triangular"`` (``2·(1 − x/c)``, maximum at
        the leading edge) puts it at one third of the chord, closer to a
        real subsonic loading.
    direction : 3 floats
        Direction of the lift in model axes (default ``+y``).

    Notes
    -----
    Each skin panel gets ``p = L'(s)/c(s) · w(x/c)`` on its projected area,
    with ``x/c`` measured between the leading- and trailing-most skin
    panels of the same spanwise strip.
    """

    total: float
    distribution: str | tuple[Sequence[float], Sequence[float]] = "elliptic"
    upper_fraction: float = 0.65
    chordwise: str = "uniform"
    direction: tuple[float, float, float] = (0.0, 1.0, 0.0)

    def chord_weight(self, xi: np.ndarray) -> np.ndarray:
        """Chordwise pressure weight at ``x/c`` = *xi* (mean 1 over [0, 1])."""
        xi = np.clip(np.asarray(xi, dtype=float), 0.0, 1.0)
        if self.chordwise == "uniform":
            return np.ones_like(xi)
        if self.chordwise == "triangular":
            return 2.0 * (1.0 - xi)
        raise ValueError(f"Unknown chordwise distribution {self.chordwise!r}")

    def shape(self, s: np.ndarray, span: float) -> np.ndarray:
        """Unnormalised lift per unit span at spanwise stations *s*."""
        s = np.asarray(s, dtype=float)
        if isinstance(self.distribution, str):
            if self.distribution == "elliptic":
                return np.sqrt(np.clip(1.0 - (s / span) ** 2, 0.0, None))
            if self.distribution == "uniform":
                return np.ones_like(s)
            raise ValueError(f"Unknown lift distribution {self.distribution!r}")
        ys, vals = self.distribution
        return np.interp(s, ys, vals)


@dataclass
class LoadCase:
    """One static load case (one Nastran subcase).

    Parameters
    ----------
    name : str
        Subcase title.
    lift : SpanwiseLift or None
    load_factor : float
        Vertical load factor *n*; the structure's own mass is loaded with
        ``n · g`` along *gravity_direction* (``GRAV`` card).  ``0`` disables
        the inertia load.
    g : float
        Gravitational acceleration [m/s²].
    gravity_direction : 3 floats
        Direction of the weight in model axes (default ``-y``).
    """

    name: str
    lift: SpanwiseLift | None = None
    load_factor: float = 1.0
    g: float = G0
    gravity_direction: tuple[float, float, float] = (0.0, -1.0, 0.0)


@dataclass
class StaticAnalysis:
    """Linear static (SOL 101) analysis definition.

    Parameters
    ----------
    load_cases : list[LoadCase]
    title : str
    clamp_dofs : str
        DOFs fixed at the root rib (``"123456"`` = clamped).
    params : dict
        ``PARAM`` cards.  The defaults are valid for MSC, Simcenter and
        MYSTRAN: OP2 output (``POST=-1``) and automatic constraint of
        singular DOFs such as the shell drilling rotation (``AUTOSPC``).
    outputs : list[str]
        Case-control output requests, written as ``<name>(PLOT) = ALL``
        except SPCFORCE, also printed so the F06 holds the reaction totals.
    """

    load_cases: list[LoadCase]
    title: str = "Wing static analysis"
    clamp_dofs: str = "123456"
    params: dict = field(default_factory=lambda: {"POST": -1, "AUTOSPC": "YES"})
    outputs: list[str] = field(
        default_factory=lambda: ["DISPLACEMENT", "STRESS", "SPCFORCE"]
    )


# ---------------------------------------------------------------------------
# Load generation on the FE model
# ---------------------------------------------------------------------------

def root_nodes(model: FEModel, tol: float = 1e-9) -> list[int]:
    """IDs of every node lying in the root rib plane (minimum span coordinate)."""
    z = np.array([n.xyz[2] for n in model.nodes.values()])
    z0 = float(z.min())
    return sorted(nid for nid, n in model.nodes.items() if abs(n.xyz[2] - z0) <= tol)


def _projected_area(pts: np.ndarray, direction: np.ndarray) -> float:
    """Area of the polygon *pts* projected on the plane normal to *direction*."""
    d = direction / np.linalg.norm(direction)
    n = np.zeros(3)
    for a, b in zip(pts, np.roll(pts, -1, axis=0)):
        n += np.cross(a, b)
    return abs(0.5 * float(n @ d))


def lift_nodal_forces(model: FEModel, wing: Wing, lift: SpanwiseLift) -> dict[int, np.ndarray]:
    """Nodal forces equivalent to *lift* on the skin elements.

    Each skin panel receives ``p(s) · A_proj`` (``s`` = panel centroid span
    position, ``A_proj`` = area projected normal to the lift direction),
    split equally between its four nodes.  Upper and lower skins are scaled
    separately so they carry exactly ``upper_fraction`` / the rest of
    ``total``.
    """
    d = np.asarray(lift.direction, dtype=float)
    d /= np.linalg.norm(d)
    forces: dict[int, np.ndarray] = {}
    for surface, share in (("upper", lift.upper_fraction), ("lower", 1.0 - lift.upper_fraction)):
        elems = model.select(component="skin", surface=surface)
        if not elems or share == 0.0:
            continue
        centroids = {e.id: np.array([model.nodes[n].xyz for n in e.nodes]).mean(axis=0)
                     for e in elems}
        # Leading / trailing x of every spanwise strip (bay, span_div)
        x_range: dict = {}
        for e in elems:
            key = (e.tags.get("bay"), e.tags.get("span_div"))
            x = centroids[e.id][0]
            lo, hi = x_range.get(key, (x, x))
            x_range[key] = (min(lo, x), max(hi, x))
        mags, node_lists = [], []
        for e in elems:
            pts = np.array([model.nodes[n].xyz for n in e.nodes])
            s = float(centroids[e.id][2])
            lo, hi = x_range[(e.tags.get("bay"), e.tags.get("span_div"))]
            xi = (centroids[e.id][0] - lo) / (hi - lo) if hi > lo else 0.5
            chord = float(wing.chord_at(np.clip(s, 0.0, wing.span)))
            p = lift.shape(s, wing.span) / chord * float(lift.chord_weight(xi))
            mags.append(p * _projected_area(pts, d))
            node_lists.append(e.nodes)
        mags = np.asarray(mags)
        if mags.sum() <= 0:
            continue
        mags *= share * lift.total / mags.sum()
        for m, nodes in zip(mags, node_lists):
            for n in nodes:
                forces.setdefault(n, np.zeros(3))
                forces[n] += 0.25 * m * d
    return forces


def structural_mass(model: FEModel) -> float:
    """Mass of the shell and bar elements [kg] (for checks)."""
    mass = 0.0
    for e in model.elements.values():
        p = model.properties[e.pid]
        rho = model.materials[p.mid].rho
        pts = np.array([model.nodes[n].xyz for n in e.nodes])
        if e.type == "CQUAD4":
            a = 0.5 * np.linalg.norm(np.cross(pts[2] - pts[0], pts[3] - pts[1]))
            mass += rho * p.t * a
        elif e.type == "CBAR":
            mass += rho * p.A * float(np.linalg.norm(pts[1] - pts[0]))
    return mass
