"""Contour resampling helpers used to build concentric rib-face meshes."""
from __future__ import annotations

import numpy as np

# Corner-attraction strength for inner-contour resampling.
_CORNER_BIAS = 4.0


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

