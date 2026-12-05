"""Nastran BDF exporter — full mesh with materials and properties.

Generates a BDF file containing:
- MAT1 cards for ribs, spars, skin and stringers.
- PSHELL cards for the three shell structural groups.
- PBAR card for the stringer bar elements.
- GRID cards for all outer-profile nodes plus inner/intermediate ring nodes.
- CQUAD4 concentric mesh per rib section (LE / Box / TE); both hollow and solid
  sections use proper non-degenerate rings (solid sections get a virtual inner
  contour contracted 95% toward the section centroid).
- CQUAD4 spar webs and skin panels between adjacent ribs, with optional
  spanwise subdivision controlled by *n_span_div*.
- CBAR stringer elements between adjacent ribs, also subdivided by *n_span_div*.

Coordinate convention (consistent with the SES exporter):
    GRID X1 = chordwise direction (LE → TE)
    GRID X2 = airfoil thickness direction
    GRID X3 = spanwise direction (root → tip)
"""
from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..rib import Rib
    from ..wing import Wing

from ..fea_props import BarProps, FEAProperties, MatProps

# -------------------------------------------------------------------------
# Property / material IDs (fixed, no collision with GRID or element IDs)
# -------------------------------------------------------------------------
_MID_RIB  = 1
_MID_SPAR = 2
_MID_SKIN = 3
_MID_STR  = 4

_PID_RIB  = 1
_PID_SPAR = 2
_PID_SKIN = 3
_PID_STR  = 4

# Element ID counters start well above the GRID ID space
_EID_RIB_START      = 10_001
_EID_SPAR_START     = 20_001
_EID_SKIN_START     = 60_001
_EID_STRINGER_START = 70_001

# Inner / intermediate ring node IDs start above the outer profile range
# (max outer profile ID ≈ 100_000 + 1_000 * n_ribs + 2*n_skin_points ≤ ~200_000)
_GID_INNER_START = 200_001

# Spanwise interpolated nodes (skin / spar / stringer intermediate rows)
_GID_INTERP_START = 300_001

# Virtual inner contour scale for solid rib sections (no cavity).
_SOLID_INNER_SCALE = 0.05

# Corner-attraction strength for inner-contour resampling.
_CORNER_BIAS = 4.0


# -------------------------------------------------------------------------
# BDF small-field writer (no external dependencies)
# -------------------------------------------------------------------------

def _real8(f: float) -> str:
    """Format a real as a Nastran small-field string of at most 8 chars.

    Nastran requires a decimal point in every real field (``2700`` would be
    read as an integer and ``7e+10`` is not valid).  Two candidates are
    built and the most accurate one that fits is returned:

    * fixed point, e.g. ``13.06123`` or ``2700.``
    * Nastran short exponent (no ``E``), e.g. ``7.+10`` or ``1.234-8``
    """
    if f == 0.0:
        return "0."
    candidates: list[str] = []

    # Fixed point: as many decimals as fit in 8 characters
    for prec in range(7, -1, -1):
        s = f"{f:.{prec}f}"
        if "." not in s:
            s += "."
        if len(s) <= 8:
            if "." in s:
                s = s.rstrip("0")
            candidates.append(s)
            break

    # Short exponential: mantissa with '.', signed exponent without 'E'
    for prec in range(6, -1, -1):
        mant, exp = f"{f:.{prec}e}".split("e")
        if "." not in mant:
            mant += "."
        else:
            mant = mant.rstrip("0")
        s = f"{mant}{int(exp):+d}"
        if len(s) <= 8:
            candidates.append(s)
            break

    def _err(s: str) -> float:
        body = s
        # Parse back the short exponent form ("1.23-4" → "1.23e-4")
        k = max(body.rfind("+"), body.rfind("-"))
        if k > 0:
            body = body[:k] + "e" + body[k:]
        try:
            return abs(float(body) - f)
        except ValueError:
            return math.inf

    return min(candidates, key=_err)


def _f8(v) -> str:
    """Format a value into exactly 8 characters for BDF small-field format."""
    if v is None:
        return "        "
    if isinstance(v, (int, np.integer)):
        return f"{int(v):>8d}"
    return f"{_real8(float(v)):>8}"


def _card(name: str, *fields) -> str:
    """Build one BDF small-field card line (max 10 × 8 = 80 chars)."""
    parts = [f"{name:<8}"] + [_f8(f) for f in fields]
    return "".join(parts)


def _grid(lines: list[str], gid: int, xyz: list[float]) -> None:
    lines.append(_card("GRID", gid, None, xyz[0], xyz[1], xyz[2]))


def _cquad4(lines: list[str], eid: int, pid: int, nodes: list[int]) -> None:
    lines.append(_card("CQUAD4", eid, pid, nodes[0], nodes[1], nodes[2], nodes[3]))


def _cbar(lines: list[str], eid: int, pid: int,
          ga: int, gb: int, x: list[float]) -> None:
    lines.append(_card("CBAR", eid, pid, ga, gb, x[0], x[1], x[2]))


def _mat1(lines: list[str], mid: int, E: float, G, nu: float,
          rho: float) -> None:
    # G=None → Nastran computes shear modulus from E and nu
    lines.append(_card("MAT1", mid, E, G, nu, rho))


def _pshell(lines: list[str], pid: int, mid1: int, t: float,
            mid2: int, mid3: int) -> None:
    # fields: PID MID1 T MID2 12I/T³ MID3
    lines.append(_card("PSHELL", pid, mid1, t, mid2, None, mid3))


def _pbar(lines: list[str], pid: int, mid: int, A: float,
          i1: float, i2: float, j: float) -> None:
    lines.append(_card("PBAR", pid, mid, A, i1, i2, j))


# -------------------------------------------------------------------------
# Geometry helpers
# -------------------------------------------------------------------------

def _resample_contour(coords: np.ndarray, n: int) -> np.ndarray:
    """Resample a closed polygon to *n* unique points by uniform arc-length."""
    diffs = np.diff(coords, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    arc = np.concatenate([[0.0], np.cumsum(seg_len)])
    s = np.linspace(0.0, arc[-1], n, endpoint=False)
    x = np.interp(s, arc, coords[:, 0])
    y = np.interp(s, arc, coords[:, 1])
    return np.column_stack([x, y])


def _curvature_biased_resample(
    coords: np.ndarray,
    n: int,
    bias: float = _CORNER_BIAS,
) -> np.ndarray:
    """Resample a closed polygon to *n* points, concentrating nodes near corners."""
    if not np.allclose(coords[0], coords[-1], atol=1e-12):
        coords = np.vstack([coords, coords[:1]])

    pts = coords[:-1]
    m   = len(pts)

    v_in  = pts - np.roll(pts,  1, axis=0)
    v_out = np.roll(pts, -1, axis=0) - pts
    l_in  = np.linalg.norm(v_in,  axis=1, keepdims=True).clip(min=1e-12)
    l_out = np.linalg.norm(v_out, axis=1, keepdims=True).clip(min=1e-12)
    cos_t = np.clip((v_in / l_in * v_out / l_out).sum(axis=1), -1.0, 1.0)
    turn  = np.arccos(cos_t)

    diffs   = np.diff(coords, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    arc     = np.concatenate([[0.0], np.cumsum(seg_len)])

    w_vert = 1.0 + bias * turn / np.pi
    w_seg  = 0.5 * (w_vert + np.roll(w_vert, -1))
    arc_w  = np.concatenate([[0.0], np.cumsum(seg_len * w_seg)])

    s_w = np.linspace(0.0, arc_w[-1], n, endpoint=False)
    s   = np.interp(s_w, arc_w, arc)

    x = np.interp(s, arc, coords[:, 0])
    y = np.interp(s, arc, coords[:, 1])
    return np.column_stack([x, y])


def _aligned_resample(inner_poly: np.ndarray, n: int,
                      ref_point: np.ndarray) -> np.ndarray:
    """Resample *inner_poly* to *n* points with corner-biased sampling,
    rotating it so its first node is as close as possible to *ref_point*."""
    pts = inner_poly[:-1]
    dists = np.linalg.norm(pts - ref_point, axis=1)
    start = int(np.argmin(dists))
    pts_rolled = np.roll(pts, -start, axis=0)
    closed = np.vstack([pts_rolled, pts_rolled[:1]])
    return _curvature_biased_resample(closed, n)


def _outer_matched_resample(
    inner_poly: np.ndarray,
    outer_coords: np.ndarray,
) -> np.ndarray:
    """Resample *inner_poly* so each inner node mirrors the arc-position of
    the corresponding outer node."""
    n = len(outer_coords)
    ref_point = outer_coords[0]

    pts = inner_poly[:-1] if np.allclose(inner_poly[0], inner_poly[-1], atol=1e-12) \
          else inner_poly
    dists = np.linalg.norm(pts - ref_point, axis=1)
    start = int(np.argmin(dists))
    pts_rolled   = np.roll(pts, -start, axis=0)
    inner_closed = np.vstack([pts_rolled, pts_rolled[:1]])

    outer_closed = np.vstack([outer_coords, outer_coords[:1]])
    o_seg = np.hypot(*np.diff(outer_closed, axis=0).T)
    o_arc = np.concatenate([[0.0], np.cumsum(o_seg)])
    L_outer = o_arc[-1]
    t = o_arc[:-1] / L_outer

    i_seg = np.hypot(*np.diff(inner_closed, axis=0).T)
    i_arc = np.concatenate([[0.0], np.cumsum(i_seg)])
    L_inner = i_arc[-1]

    s = t * L_inner
    x = np.interp(s, i_arc, inner_closed[:, 0])
    y = np.interp(s, i_arc, inner_closed[:, 1])
    return np.column_stack([x, y])


def _anchor_resample(
    inner_poly: np.ndarray,
    outer_coords: np.ndarray,
) -> np.ndarray:
    """Resample *inner_poly* to n points with start **and** end anchored."""
    n = len(outer_coords)
    pts = (inner_poly[:-1]
           if np.allclose(inner_poly[0], inner_poly[-1], atol=1e-12)
           else inner_poly)
    m = len(pts)

    i_start = int(np.argmin(np.linalg.norm(pts - outer_coords[0],  axis=1)))
    i_end   = int(np.argmin(np.linalg.norm(pts - outer_coords[-1], axis=1)))

    if i_start == i_end:
        rolled = np.roll(pts, -i_start, axis=0)
        return _resample_contour(np.vstack([rolled, rolled[:1]]), n)

    fwd: list[int] = []
    idx = i_start
    while True:
        fwd.append(idx)
        if idx == i_end:
            break
        idx = (idx + 1) % m

    bwd: list[int] = []
    idx = i_start
    while True:
        bwd.append(idx)
        if idx == i_end:
            break
        idx = (idx - 1) % m

    arc_indices = fwd if len(fwd) >= len(bwd) else bwd
    arc_pts = pts[arc_indices]

    diffs   = np.diff(arc_pts, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    arc     = np.concatenate([[0.0], np.cumsum(seg_len)])
    s = np.linspace(0.0, arc[-1], n)
    return np.column_stack([
        np.interp(s, arc, arc_pts[:, 0]),
        np.interp(s, arc, arc_pts[:, 1]),
    ])


def _section_gids_and_coords(
    rib: Rib,
) -> list[tuple[list[int], np.ndarray]]:
    """Return outer-ring GIDs and coordinates per section."""
    profile_x, profile_y = rib.profile
    n_sp = rib.n_skin_points
    n_spars = len(rib.spar_positions)
    ps = rib.ids.point_start

    upper_idx = [rib.spar_ids[i] - ps for i in range(n_spars)]
    lower_idx = list(reversed(
        [rib.spar_ids[n_spars + i] - ps for i in range(n_spars)]
    ))

    upper_bounds = [0] + upper_idx + [n_sp - 1]
    lower_bounds = [len(profile_x) - 2] + lower_idx + [n_sp]

    result: list[tuple[list[int], np.ndarray]] = []
    for s in range(n_spars + 1):
        u_start = upper_bounds[s]
        u_end   = upper_bounds[s + 1]
        l_from  = lower_bounds[s + 1]
        l_to    = lower_bounds[s]

        gids = (
            [ps + i for i in range(u_start, u_end + 1)]
            + [ps + i for i in range(l_from, l_to + 1)]
        )
        coords = np.column_stack([
            np.concatenate([profile_x[u_start:u_end + 1],
                            profile_x[l_from:l_to + 1]]),
            np.concatenate([profile_y[u_start:u_end + 1],
                            profile_y[l_from:l_to + 1]]),
        ])
        result.append((gids, coords))

    return result


# -------------------------------------------------------------------------
# BDF card builders (operate on a lines list instead of a BDF model object)
# -------------------------------------------------------------------------

def _add_rib_outer_grids(rib: Rib, lines: list[str]) -> None:
    """Add the 2*N-2 outer profile GRID nodes of *rib*."""
    px, py = rib.profile
    n_unique = len(px) - 1
    y = rib.span_position
    ps = rib.ids.point_start
    for j in range(n_unique):
        _grid(lines, ps + j, [float(px[j]), float(py[j]), y])


def _add_rib_face(
    rib: Rib,
    n_layers: int,
    lines: list[str],
    gid_counter,
    eid_counter,
) -> None:
    """Add concentric-ring CQUAD4 face mesh for *rib*."""
    y = rib.span_position
    n_secs = len(rib.spar_positions) + 1
    inner_profs = rib.inner_profiles or ([None] * n_secs)

    for sec_idx, (outer_gids, outer_coords) in enumerate(
        _section_gids_and_coords(rib)
    ):
        n = len(outer_gids)
        inner_prof = inner_profs[sec_idx]

        if inner_prof is not None:
            ix, iy = inner_prof
            inner_coords = _anchor_resample(
                np.column_stack([ix, iy]), outer_coords
            )
        else:
            centroid = outer_coords.mean(axis=0)
            r = _SOLID_INNER_SCALE * float(
                np.linalg.norm(outer_coords - centroid, axis=1).max()
            )
            start_angle = float(np.arctan2(
                outer_coords[0, 1] - centroid[1],
                outer_coords[0, 0] - centroid[0],
            ))
            oc = np.vstack([outer_coords, outer_coords[:1]])
            signed_area = 0.5 * float(np.sum(
                oc[:-1, 0] * oc[1:, 1] - oc[1:, 0] * oc[:-1, 1]
            ))
            direction = 1.0 if signed_area >= 0.0 else -1.0
            angles = start_angle + direction * np.linspace(
                0.0, 2.0 * np.pi, n, endpoint=False
            )
            inner_coords = centroid + r * np.column_stack(
                [np.cos(angles), np.sin(angles)]
            )

        rings: list[list[int]] = [outer_gids]

        for layer in range(1, n_layers + 1):
            t = layer / n_layers
            rc = (1.0 - t) * outer_coords + t * inner_coords
            rg: list[int] = []
            for j in range(n):
                gid = next(gid_counter)
                _grid(lines, gid, [float(rc[j, 0]), float(rc[j, 1]), y])
                rg.append(gid)
            rings.append(rg)

        for k in range(n_layers):
            r0, r1 = rings[k], rings[k + 1]
            for j in range(n):
                j1 = (j + 1) % n
                _cquad4(lines, next(eid_counter), _PID_RIB,
                        [r0[j], r0[j1], r1[j1], r1[j]])


def _interp_span_rows(
    r: Rib,
    r1: Rib,
    n_sub: int,
    lines: list[str],
    gid_counter,
) -> list[list[int]]:
    """Create *n_sub* - 1 intermediate profile-node rows between ribs *r* / *r1*."""
    if n_sub <= 1:
        return []
    n_unique = len(r.profile[0]) - 1
    px_r,  pz_r  = r.profile
    px_r1, pz_r1 = r1.profile
    y_r,   y_r1  = r.span_position, r1.span_position
    rows: list[list[int]] = []
    for k in range(1, n_sub):
        t = k / n_sub
        y_k = (1.0 - t) * y_r + t * y_r1
        row: list[int] = []
        for j in range(n_unique):
            gid = next(gid_counter)
            _grid(lines, gid, [
                float((1.0 - t) * px_r[j] + t * px_r1[j]),
                float((1.0 - t) * pz_r[j] + t * pz_r1[j]),
                y_k,
            ])
            row.append(gid)
        rows.append(row)
    return rows


def _add_spar_elements(
    r: Rib,
    r1: Rib,
    lines: list[str],
    eid_counter,
    interp_rows: list[list[int]] = (),
) -> None:
    """Add CQUAD4 spar web panels between adjacent ribs *r* / *r1*."""
    ns = len(r.spar_positions)

    def _spar_row(rib: Rib, row: list[int]) -> list[int]:
        p = rib.ids.point_start
        return [row[rib.spar_ids[k] - p] for k in range(2 * ns)]

    r0_spar = list(r.spar_ids)
    r1_spar = list(r1.spar_ids)
    all_rows = (
        [r0_spar]
        + [_spar_row(r, row) for row in interp_rows]
        + [r1_spar]
    )
    for row_a, row_b in zip(all_rows, all_rows[1:]):
        for k in range(ns):
            _cquad4(lines, next(eid_counter), _PID_SPAR,
                    [row_a[k], row_b[k],
                     row_b[2 * ns - 1 - k], row_a[2 * ns - 1 - k]])


def _add_skin_elements(
    r: Rib,
    r1: Rib,
    lines: list[str],
    eid_counter,
    interp_rows: list[list[int]] = (),
) -> None:
    """Add CQUAD4 skin panels between adjacent ribs."""
    n_unique = len(r.profile[0]) - 1
    ps0 = r.ids.point_start
    ps1 = r1.ids.point_start
    r0_row = [ps0 + j for j in range(n_unique)]
    r1_row = [ps1 + j for j in range(n_unique)]
    all_rows = [r0_row] + list(interp_rows) + [r1_row]
    for row_a, row_b in zip(all_rows, all_rows[1:]):
        for j in range(n_unique):
            j1 = (j + 1) % n_unique
            _cquad4(lines, next(eid_counter), _PID_SKIN,
                    [row_a[j], row_a[j1], row_b[j1], row_b[j]])


def _add_stringer_elements(
    r: Rib,
    r1: Rib,
    lines: list[str],
    eid_counter,
    interp_rows: list[list[int]] = (),
) -> None:
    """Add CBAR stringer elements between adjacent ribs."""
    def _str_row(rib: Rib, row: list[int]) -> list[int]:
        p = rib.ids.point_start
        return [row[sid - p] for sid in rib.stringer_ids]

    r0_str = list(r.stringer_ids)
    r1_str = list(r1.stringer_ids)
    all_rows = (
        [r0_str]
        + [_str_row(r, row) for row in interp_rows]
        + [r1_str]
    )
    for row_a, row_b in zip(all_rows, all_rows[1:]):
        for ga, gb in zip(row_a, row_b):
            _cbar(lines, next(eid_counter), _PID_STR, ga, gb, [1.0, 0.0, 0.0])


# -------------------------------------------------------------------------
# Public API
# -------------------------------------------------------------------------

def save_bdf(
    wing: Wing,
    filename: str | None = None,
    fea: FEAProperties | None = None,
    n_rib_layers: int = 2,
    n_span_div: int = 1,
) -> None:
    """Write a Nastran BDF file with a full structural mesh.

    The file contains MAT1, PSHELL, PBAR, GRID, CQUAD4 and CBAR cards
    ready for a linear static analysis.

    Parameters
    ----------
    wing : Wing
    filename : str or None
        Output filename.  Defaults to ``Wing_<span>m_<n_ribs>_sections.bdf``.
    fea : FEAProperties or None
        Material and section properties.  If *None*, ``wing.fea_properties``
        is used.
    n_rib_layers : int
        Number of concentric CQUAD4 rings per rib section.  Default is ``2``.
    n_span_div : int
        Number of spanwise divisions per rib bay.  Default is ``1``.

    Raises
    ------
    ValueError
        If no :class:`FEAProperties` are available.
    """
    if fea is None:
        fea = wing.fea_properties
    if fea is None:
        raise ValueError(
            "FEAProperties are required for BDF export.  "
            "Pass fea= to save_bdf() or set wing.fea_properties."
        )

    if filename is None:
        filename = f"Wing_{wing.span:.0f}m_{wing.n_ribs:.0f}_sections.bdf"

    lines: list[str] = [
        "$ Nastran BDF generated by Patran_Wing_Creation",
        "SOL 101",
        "CEND",
        "BEGIN BULK",
    ]

    # ------------------------------------------------------------------
    # Materials
    # ------------------------------------------------------------------
    _mat1(lines, _MID_RIB,  fea.rib.E,      None, fea.rib.nu,      fea.rib.rho)
    _mat1(lines, _MID_SPAR, fea.spar.E,     None, fea.spar.nu,     fea.spar.rho)
    _mat1(lines, _MID_SKIN, fea.skin.E,     None, fea.skin.nu,     fea.skin.rho)
    _mat1(lines, _MID_STR,  fea.stringer.E, None, fea.stringer.nu, fea.stringer.rho)

    # ------------------------------------------------------------------
    # 2-D properties (PSHELL)
    # ------------------------------------------------------------------
    _pshell(lines, _PID_RIB,  _MID_RIB,  fea.rib.t,  _MID_RIB,  _MID_RIB)
    _pshell(lines, _PID_SPAR, _MID_SPAR, fea.spar.t, _MID_SPAR, _MID_SPAR)
    _pshell(lines, _PID_SKIN, _MID_SKIN, fea.skin.t, _MID_SKIN, _MID_SKIN)

    # ------------------------------------------------------------------
    # 1-D property (PBAR)
    # ------------------------------------------------------------------
    b = fea.stringer_bar
    _pbar(lines, _PID_STR, _MID_STR, b.A, b.I1, b.I2, b.J)

    # ------------------------------------------------------------------
    # Element ID counters (independent ranges per element group)
    # ------------------------------------------------------------------
    eid_rib      = itertools.count(_EID_RIB_START)
    eid_spar     = itertools.count(_EID_SPAR_START)
    eid_skin     = itertools.count(_EID_SKIN_START)
    eid_stringer = itertools.count(_EID_STRINGER_START)
    gid_inner    = itertools.count(_GID_INNER_START)
    gid_interp   = itertools.count(_GID_INTERP_START)

    # ------------------------------------------------------------------
    # Grid points + rib face elements
    # ------------------------------------------------------------------
    for rib in wing.ribs:
        _add_rib_outer_grids(rib, lines)
        _add_rib_face(rib, n_rib_layers, lines, gid_inner, eid_rib)

    # ------------------------------------------------------------------
    # Spanwise elements (spar webs, skin panels, stringers)
    # ------------------------------------------------------------------
    for r, r1 in zip(wing.ribs, wing.ribs[1:]):
        rows = _interp_span_rows(r, r1, n_span_div, lines, gid_interp)
        _add_spar_elements(r, r1, lines, eid_spar, rows)
        _add_skin_elements(r, r1, lines, eid_skin, rows)
        _add_stringer_elements(r, r1, lines, eid_stringer, rows)

    # ------------------------------------------------------------------
    # Write file
    # ------------------------------------------------------------------
    lines.append("ENDDATA")
    with open(filename, "w") as fh:
        fh.write("\n".join(lines) + "\n")
