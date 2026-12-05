"""Airfoil definitions.

Every airfoil implements :meth:`Airfoil.evaluate`, which returns the upper
and lower surface coordinates of the unit-chord profile at the requested
chordwise stations, and :meth:`Airfoil.to_spec`, a JSON-serialisable
description that :func:`airfoil_from_spec` turns back into an airfoil.

Available types:

* :class:`NACAAirfoil`       — analytic NACA 4-digit (spec: ``"2412"``)
* :class:`CoordinateAirfoil` — tabulated coordinates (Selig / Lednicer
  ``.dat`` files or arrays)
* :class:`CSTAirfoil`        — Kulfan class-shape transformation
* :class:`BlendedAirfoil`    — linear blend of two airfoils (spanwise
  interpolation; not serialisable on its own)
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import quad


class Airfoil(ABC):
    """Unit-chord airfoil (LE at x = 0, TE at x = 1)."""

    designation: str = ""

    @abstractmethod
    def evaluate(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Upper ``(xu, yu)`` and lower ``(xl, yl)`` surface coordinates at
        the chordwise stations *x* in [0, 1].  At ``x = 0`` both surfaces
        must meet at the leading edge."""

    @abstractmethod
    def to_spec(self) -> Any:
        """JSON-serialisable description (see :func:`airfoil_from_spec`)."""

    # ------------------------------------------------------------------
    # Section properties (numerical, from a dense closed contour)
    # ------------------------------------------------------------------

    def _dense_contour(self, n: int = 400) -> np.ndarray:
        x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
        xu, yu, xl, yl = self.evaluate(x)
        return np.column_stack([
            np.concatenate([xu, xl[::-1]]),
            np.concatenate([yu, yl[::-1]]),
        ])

    def _polygon_props(self) -> tuple[float, np.ndarray]:
        c = self._dense_contour()
        x, y = c[:, 0], c[:, 1]
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cross = x * y1 - x1 * y
        a = 0.5 * cross.sum()
        cx = ((x + x1) * cross).sum() / (6.0 * a)
        cy = ((y + y1) * cross).sum() / (6.0 * a)
        return abs(a), np.array([cx, cy])

    @property
    def area(self) -> float:
        """Cross-section area of the unit-chord airfoil (cached)."""
        if getattr(self, "_area", None) is None:
            self._area, self._cg = self._polygon_props()
        return self._area

    @property
    def cg(self) -> np.ndarray:
        """Centroid ``[x, y]`` of the unit-chord airfoil (cached)."""
        if getattr(self, "_cg", None) is None:
            self._area, self._cg = self._polygon_props()
        return self._cg

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.designation!r})"


# ---------------------------------------------------------------------------
# NACA 4-digit
# ---------------------------------------------------------------------------

class NACAAirfoil(Airfoil):
    """NACA 4-digit airfoil geometry and cross-section properties.

    Parameters
    ----------
    designation : str
        4-digit NACA code, e.g. ``"6412"``, ``"2412"``, ``"0012"``.
    """

    def __init__(self, designation: str = "6412") -> None:
        if len(designation) != 4 or not designation.isdigit():
            raise ValueError(f"Expected 4-digit NACA code, got '{designation}'")
        self.designation = designation
        self.max_camber = int(designation[0]) / 100.0
        self.camber_position = int(designation[1]) / 10.0
        self.thickness = int(designation[2:4]) / 100.0
        self._area: float | None = None
        self._cg: np.ndarray | None = None
        self._from_code = True

    @classmethod
    def from_params(
        cls, max_camber: float, camber_position: float, thickness: float
    ) -> NACAAirfoil:
        """Create an airfoil from raw NACA parameters (fractions of chord).

        Useful for interpolated profiles where parameters don't map to
        exact integer NACA digits.
        """
        instance = cls.__new__(cls)
        instance.designation = (
            f"{max_camber*100:.1f}/{camber_position*10:.1f}/{thickness*100:.1f}"
        )
        instance.max_camber = max_camber
        instance.camber_position = camber_position
        instance.thickness = thickness
        instance._area = None
        instance._cg = None
        instance._from_code = False
        return instance

    def to_spec(self) -> Any:
        if self._from_code:
            return self.designation
        return {"type": "naca4", "max_camber": self.max_camber,
                "camber_position": self.camber_position, "thickness": self.thickness}

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        x = np.clip(x, 0.0, 1.0)

        m = self.max_camber
        p = self.camber_position
        t = self.thickness

        # Thickness distribution
        yt = 5.0 * t * (
            0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
            + 0.2843 * x**3 - 0.1015 * x**4
        )

        # Camber line and its slope
        if p == 0 or m == 0:
            yc = np.zeros_like(x)
            dyc_dx = np.zeros_like(x)
        else:
            yc = np.where(
                x < p,
                m / p**2 * (2.0 * p * x - x**2),
                m / (1.0 - p) ** 2 * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
            )
            dyc_dx = np.where(
                x < p,
                2.0 * m / p**2 * (p - x),
                2.0 * m / (1.0 - p) ** 2 * (p - x),
            )

        theta = np.arctan(dyc_dx)

        xu = x - yt * np.sin(theta)
        yu = yc + yt * np.cos(theta)
        xl = x + yt * np.sin(theta)
        yl = yc - yt * np.cos(theta)

        return xu, yu, xl, yl

    # Analytic-integral properties (kept for backward compatibility)
    @property
    def area(self) -> float:
        if self._area is None:
            self._area = quad(
                lambda x: self.evaluate(x)[1] - self.evaluate(x)[3], 0, 1
            )[0]
        return self._area

    @property
    def cg(self) -> np.ndarray:
        if self._cg is None:
            a = self.area
            cx = quad(
                lambda x: (self.evaluate(x)[1] - self.evaluate(x)[3]) * x, 0, 1
            )[0] / a
            cy = quad(
                lambda x: (self.evaluate(x)[1] ** 2 - self.evaluate(x)[3] ** 2) / 2,
                0, 1,
            )[0] / a
            self._cg = np.array([cx, cy])
        return self._cg


# ---------------------------------------------------------------------------
# Tabulated coordinates
# ---------------------------------------------------------------------------

def _monotone_surface(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sort a surface by x and drop repeated stations."""
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    keep = np.concatenate([[True], np.diff(x) > 1e-12])
    return x[keep], y[keep]


class CoordinateAirfoil(Airfoil):
    """Airfoil defined by tabulated coordinates.

    Parameters
    ----------
    x, y : array_like
        Closed or open contour in **Selig order**: from the trailing edge
        along the upper surface to the leading edge, then along the lower
        surface back to the trailing edge.
    name : str
        Designation (e.g. the first line of a ``.dat`` file).
    normalize : bool
        Translate / scale so that the leading edge (minimum x) is at
        ``x = 0`` and the chord is 1 (default ``True``).  The profile is
        not de-rotated.

    Notes
    -----
    The surfaces are interpolated linearly in x, so ``evaluate`` returns
    ``xu = xl = x``.  A blunt trailing edge is supported by the geometry,
    but the rib contour closes on the upper-surface TE point (the lower TE
    point is dropped, see ``transform_airfoil_points``).
    """

    def __init__(self, x, y, name: str = "", normalize: bool = True) -> None:
        x = np.asarray(x, dtype=float).ravel()
        y = np.asarray(y, dtype=float).ravel()
        if len(x) != len(y) or len(x) < 5:
            raise ValueError("CoordinateAirfoil needs matching x/y arrays with >= 5 points")
        i_le = int(np.argmin(x))
        if normalize:
            x_le, y_le = x[i_le], y[i_le]
            chord = float(x.max() - x_le)
            if chord <= 0:
                raise ValueError("Degenerate airfoil coordinates (zero chord)")
            x = (x - x_le) / chord
            y = (y - y_le) / chord
        self._x, self._y = x, y
        upper = (x[: i_le + 1], y[: i_le + 1])
        lower = (x[i_le:], y[i_le:])
        self._xu, self._yu = _monotone_surface(*upper)
        self._xl, self._yl = _monotone_surface(*lower)
        if np.mean(self._yu) < np.mean(np.interp(self._xu, self._xl, self._yl)):
            # Contour given lower-first: swap so "upper" is the upper surface
            self._xu, self._yu, self._xl, self._yl = self._xl, self._yl, self._xu, self._yu
        self.designation = name or "coordinates"
        self._area = None
        self._cg = None

    @classmethod
    def from_file(cls, path, normalize: bool = True) -> "CoordinateAirfoil":
        """Read a Selig or Lednicer ``.dat`` file."""
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        name = ""
        rows: list[list[float]] = []
        for line in lines:
            parts = line.replace(",", " ").split()
            if not parts:
                continue
            try:
                vals = [float(v) for v in parts[:2]]
            except ValueError:
                if not rows and not name:
                    name = line.strip()
                continue
            if len(vals) == 2:
                rows.append(vals)
        if not rows:
            raise ValueError(f"No coordinates found in {path}")
        data = np.array(rows)
        # Lednicer: first row holds the point counts of each surface (> 1)
        if data[0, 0] > 1.5 and data[0, 1] > 1.5:
            n_up, n_lo = int(data[0, 0]), int(data[0, 1])
            pts = data[1:]
            up, lo = pts[:n_up], pts[n_up:n_up + n_lo]  # both LE → TE
            contour = np.vstack([up[::-1], lo[1:] if np.allclose(lo[0], up[0]) else lo])
        else:
            contour = data
        return cls(contour[:, 0], contour[:, 1], name=name or Path(path).stem,
                   normalize=normalize)

    def to_spec(self) -> Any:
        return {"type": "coordinates", "name": self.designation,
                "x": self._x.tolist(), "y": self._y.tolist()}

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        yu = np.interp(x, self._xu, self._yu)
        yl = np.interp(x, self._xl, self._yl)
        return x.copy(), yu, x.copy(), yl


# ---------------------------------------------------------------------------
# CST (Kulfan)
# ---------------------------------------------------------------------------

class CSTAirfoil(Airfoil):
    """Class-shape transformation airfoil (Kulfan).

    ``y(x) = C(x) · S(x) + x · Δz_te/2`` with ``C = x^N1 (1-x)^N2`` and
    ``S`` a Bernstein polynomial with the given weights.

    Parameters
    ----------
    upper, lower : list[float]
        Bernstein weights of the upper / lower surface (lower weights are
        usually negative).
    te_thickness : float
        Total trailing-edge thickness (fraction of chord).
    n1, n2 : float
        Class-function exponents (0.5, 1.0 for a round-nose airfoil).
    """

    def __init__(self, upper, lower, te_thickness: float = 0.0,
                 n1: float = 0.5, n2: float = 1.0, name: str = "") -> None:
        self.upper = [float(v) for v in upper]
        self.lower = [float(v) for v in lower]
        if not self.upper or not self.lower:
            raise ValueError("CSTAirfoil needs at least one weight per surface")
        self.te_thickness = float(te_thickness)
        self.n1, self.n2 = float(n1), float(n2)
        self.designation = name or f"CST{len(self.upper)}x{len(self.lower)}"
        self._area = None
        self._cg = None

    def _surface(self, x: np.ndarray, w: list[float], dz: float) -> np.ndarray:
        n = len(w) - 1
        c = x ** self.n1 * (1.0 - x) ** self.n2
        s = sum(wi * math.comb(n, i) * x ** i * (1.0 - x) ** (n - i)
                for i, wi in enumerate(w))
        return c * s + x * dz

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
        half = 0.5 * self.te_thickness
        return (x.copy(), self._surface(x, self.upper, half),
                x.copy(), self._surface(x, self.lower, -half))

    def to_spec(self) -> Any:
        spec = {"type": "cst", "upper": self.upper, "lower": self.lower,
                "te_thickness": self.te_thickness, "n1": self.n1, "n2": self.n2}
        if not self.designation.startswith("CST"):
            spec["name"] = self.designation
        return spec


# ---------------------------------------------------------------------------
# Spanwise blend
# ---------------------------------------------------------------------------

class BlendedAirfoil(Airfoil):
    """Linear blend ``(1-t)·a + t·b`` of two airfoils' surface coordinates."""

    def __init__(self, a: Airfoil, b: Airfoil, t: float) -> None:
        self.a, self.b, self.t = a, b, float(t)
        self.designation = f"{a.designation}~{b.designation}@{self.t:.3f}"
        self._area = None
        self._cg = None

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ea, eb = self.a.evaluate(x), self.b.evaluate(x)
        return tuple((1.0 - self.t) * u + self.t * v for u, v in zip(ea, eb))

    def to_spec(self) -> Any:
        raise TypeError("BlendedAirfoil is derived from a distribution; "
                        "serialise its end airfoils instead")


# ---------------------------------------------------------------------------
# Spec parsing
# ---------------------------------------------------------------------------

def airfoil_from_spec(spec: Any) -> Airfoil:
    """Build an airfoil from its spec.

    Accepted specs:

    * an :class:`Airfoil` instance (returned as is);
    * ``"2412"`` — NACA 4-digit code;
    * ``"path/to/file.dat"`` — coordinate file;
    * ``{"type": "naca4", "code": "2412"}`` or
      ``{"type": "naca4", "max_camber": …, "camber_position": …, "thickness": …}``;
    * ``{"type": "coordinates", "x": […], "y": […], "name": …}``;
    * ``{"type": "file", "path": …}``;
    * ``{"type": "cst", "upper": […], "lower": […], "te_thickness": …}``.
    """
    if isinstance(spec, Airfoil):
        return spec
    if isinstance(spec, str):
        if len(spec) == 4 and spec.isdigit():
            return NACAAirfoil(spec)
        if spec.lower().endswith(".dat") or Path(spec).is_file():
            return CoordinateAirfoil.from_file(spec)
        raise ValueError(f"Unrecognised airfoil spec {spec!r} "
                         "(expected a 4-digit NACA code or a .dat file)")
    if isinstance(spec, dict):
        kind = spec.get("type")
        if kind == "naca4":
            if "code" in spec:
                return NACAAirfoil(str(spec["code"]))
            return NACAAirfoil.from_params(
                float(spec["max_camber"]), float(spec["camber_position"]),
                float(spec["thickness"]),
            )
        if kind == "coordinates":
            # Stored coordinates are already normalised
            return CoordinateAirfoil(spec["x"], spec["y"], name=spec.get("name", ""),
                                     normalize=spec.get("normalize", False))
        if kind == "file":
            return CoordinateAirfoil.from_file(spec["path"])
        if kind == "cst":
            return CSTAirfoil(spec["upper"], spec["lower"],
                              te_thickness=spec.get("te_thickness", 0.0),
                              n1=spec.get("n1", 0.5), n2=spec.get("n2", 1.0),
                              name=spec.get("name", ""))
        raise ValueError(f"Unknown airfoil spec type {kind!r}")
    raise TypeError(f"Cannot build an airfoil from {type(spec).__name__}")
