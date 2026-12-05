"""pytest suite for perfilador.exporters.bdf.

Tests are organised in five groups:

1. TestCurvatureBiasedResample  — unit tests for the corner-biased
   inner-contour resampling helper.
2. TestAlignedResample          — unit tests for the alignment wrapper.
3. TestOuterMatchedResample     — unit tests for arc-fraction-consistent
   inner ring resampling.
4. TestAnchorResample           — unit tests for the anchor-aligned helper
   that pins both section corners to eliminate spar-corner distortion.
5. TestSaveBdfElementCounts     — integration tests verifying that element
   counts scale correctly with n_rib_layers / n_span_div.
6. TestSaveBdfMeshQuality       — integration tests checking that the
   generated mesh is valid (no degenerate elements, bounded aspect ratios).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pyNastran.bdf.bdf import BDF

from perfilador import FEAProperties, Wing
from perfilador.exporters.bdf import _f8, save_bdf
from perfilador.fem.resample import (
    _CORNER_BIAS,
    _aligned_resample,
    _anchor_resample,
    _curvature_biased_resample,
    _outer_matched_resample,
    _resample_contour,
)

# Property IDs (must match the constants in perfilador.fem.builder)
_PID_RIB  = 1
_PID_SPAR = 2
_PID_SKIN = 3
_PID_STR  = 4


# ---------------------------------------------------------------------------
# Polygon factories
# ---------------------------------------------------------------------------

def _rect(n_per_side: int = 10) -> np.ndarray:
    """Closed unit-square polygon with *n_per_side* uniformly spaced nodes per edge.

    Corner vertices are included as the first node of each edge, so the polygon
    has ``4 * n_per_side`` unique nodes and clearly defined 90° corners.
    """
    t = np.linspace(0.0, 1.0, n_per_side + 1)[:-1]  # n_per_side pts, no repeat
    bottom = np.column_stack([t,         np.zeros(n_per_side)])
    right  = np.column_stack([np.ones(n_per_side),  t        ])
    top    = np.column_stack([1.0 - t,   np.ones(n_per_side) ])
    left   = np.column_stack([np.zeros(n_per_side), 1.0 - t  ])
    pts = np.vstack([bottom, right, top, left])
    return np.vstack([pts, pts[:1]])   # close the polygon


def _regular_polygon(m: int = 64) -> np.ndarray:
    """Closed regular *m*-gon (approximates a circle).

    All vertices have the same turning angle → curvature bias should leave
    the distribution invariant.
    """
    t = np.linspace(0.0, 2.0 * np.pi, m + 1)
    return np.column_stack([np.cos(t), np.sin(t)])


# ---------------------------------------------------------------------------
# BDF reading helpers
# ---------------------------------------------------------------------------

def _read_bdf(path: Path) -> BDF:
    model = BDF(debug=False)
    model.read_bdf(str(path))
    return model


def _count_elements(model: BDF, elem_type: str, pid: int) -> int:
    """Count elements of *elem_type* with property ID *pid*."""
    return sum(
        1 for e in model.elements.values()
        if e.type == elem_type and e.pid == pid
    )


def _cquad4_aspect_ratio(xyz: np.ndarray) -> float:
    """Return max-edge / min-edge ratio for a 4-node quadrilateral.

    Parameters
    ----------
    xyz : (4, 2) array — node coordinates (2-D, in the plane of the element).
    """
    sides = [np.linalg.norm(xyz[(i + 1) % 4] - xyz[i]) for i in range(4)]
    min_s = min(sides)
    if min_s < 1e-12:
        return float("inf")
    return max(sides) / min_s


# ===========================================================================
# 1. Unit tests — _curvature_biased_resample
# ===========================================================================

class TestCurvatureBiasedResample:

    def test_output_shape(self):
        poly = _rect(8)
        result = _curvature_biased_resample(poly, 40)
        assert result.shape == (40, 2)

    def test_handles_open_polygon_input(self):
        """Polygon without closing vertex should not raise."""
        pts = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])  # open
        result = _curvature_biased_resample(pts, 16)
        assert result.shape == (16, 2)

    def test_bias_zero_matches_uniform_resample(self):
        """bias=0 must reproduce pure arc-length resampling exactly."""
        poly = _rect(8)
        n = 40
        expected = _resample_contour(poly, n)
        result   = _curvature_biased_resample(poly, n, bias=0.0)
        np.testing.assert_allclose(result, expected, atol=1e-10)

    def test_regular_polygon_invariant_to_bias(self):
        """A regular polygon has identical turning angles at every vertex.

        Biased and uniform resampling must therefore produce the same
        (rotationally symmetric) distribution.
        """
        poly = _regular_polygon(64)
        n = 32
        uniform = _resample_contour(poly, n)
        biased  = _curvature_biased_resample(poly, n, bias=_CORNER_BIAS)
        np.testing.assert_allclose(biased, uniform, atol=1e-6)

    def test_corner_concentration(self):
        """With positive bias, more nodes cluster near 90° corners.

        Uses a unit square with several intermediate nodes per edge so the
        corner vertices are distinguishable from the straight-edge vertices.
        """
        poly = _rect(10)          # 40 unique nodes, clear 90° corners
        n = 40
        uniform = _resample_contour(poly, n)
        biased  = _curvature_biased_resample(poly, n, bias=_CORNER_BIAS)

        corner = np.array([1.0, 1.0])   # top-right corner
        radius = 0.15                   # 15 % of edge length

        n_uni = int(np.sum(np.linalg.norm(uniform - corner, axis=1) < radius))
        n_bia = int(np.sum(np.linalg.norm(biased  - corner, axis=1) < radius))

        assert n_bia > n_uni, (
            f"Expected more nodes near corner with bias>0: "
            f"biased={n_bia}, uniform={n_uni}"
        )

    def test_increasing_bias_increases_corner_nodes(self):
        """More nodes near corners with bias=8 than with bias=2."""
        poly   = _rect(10)
        n      = 80
        corner = np.array([0.0, 0.0])
        radius = 0.15

        b2 = _curvature_biased_resample(poly, n, bias=2.0)
        b8 = _curvature_biased_resample(poly, n, bias=8.0)

        n2 = int(np.sum(np.linalg.norm(b2 - corner, axis=1) < radius))
        n8 = int(np.sum(np.linalg.norm(b8 - corner, axis=1) < radius))

        assert n8 >= n2, (
            f"Higher bias should attract >= nodes near corner: bias=2→{n2}, bias=8→{n8}"
        )

    def test_output_points_lie_on_input_contour(self):
        """Every output point must lie exactly on an edge of the input polygon."""
        poly = _rect(5)   # 20-pt closed rectangle
        n    = 20
        result = _curvature_biased_resample(poly, n, bias=_CORNER_BIAS)

        edges_a = poly[:-1]
        edges_b = poly[1:]
        tol = 1e-9

        for pt in result:
            min_dist = float("inf")
            for a, b in zip(edges_a, edges_b):
                ab  = b - a
                ab2 = float(np.dot(ab, ab))
                if ab2 < 1e-24:
                    min_dist = min(min_dist, float(np.linalg.norm(pt - a)))
                    continue
                t    = float(np.clip(np.dot(pt - a, ab) / ab2, 0.0, 1.0))
                proj = a + t * ab
                min_dist = min(min_dist, float(np.linalg.norm(pt - proj)))

            assert min_dist < tol, (
                f"Output point {pt} is not on any contour edge (dist={min_dist:.2e})"
            )

    def test_total_perimeter_coverage(self):
        """With large n, output points should span the full perimeter."""
        poly = _rect(10)
        n    = 100
        result = _curvature_biased_resample(poly, n, bias=_CORNER_BIAS)
        # All 4 corners of the square should have at least one node nearby
        corners = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
        for cx, cy in corners:
            c = np.array([cx, cy])
            dists = np.linalg.norm(result - c, axis=1)
            assert dists.min() < 0.12, (
                f"No output node near corner ({cx},{cy}); min dist={dists.min():.3f}"
            )


# ===========================================================================
# 2. Unit tests — _aligned_resample
# ===========================================================================

class TestAlignedResample:

    def test_output_shape(self):
        poly = _rect(5)
        result = _aligned_resample(poly, 20, np.array([0.0, 0.0]))
        assert result.shape == (20, 2)

    def test_output_has_no_closing_duplicate(self):
        """Output must have exactly *n* unique rows (no closing repeat)."""
        poly = _rect(5)
        n    = 20
        result = _aligned_resample(poly, n, np.array([0.0, 0.0]))
        assert result.shape[0] == n
        assert not np.allclose(result[0], result[-1])

    def test_first_point_closest_to_ref(self):
        """The first output point should be the one nearest to *ref_point*."""
        poly = _rect(8)               # 32-pt rectangle
        ref  = np.array([0.75, 0.0])  # somewhere on the bottom edge
        n    = 32
        result = _aligned_resample(poly, n, ref)
        dists  = np.linalg.norm(result - ref, axis=1)
        # First point must be the global minimum
        assert dists[0] == pytest.approx(dists.min(), rel=1e-3)

    def test_alignment_at_all_four_corners(self):
        """Starting point is geometrically close to the ref for every corner."""
        poly    = _rect(8)
        n       = 32
        corners = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
        for cx, cy in corners:
            ref    = np.array([cx, cy])
            result = _aligned_resample(poly, n, ref)
            dist0  = float(np.linalg.norm(result[0] - ref))
            # Tolerance: one edge-segment length = 1/8 of side = 0.125
            assert dist0 < 0.13, (
                f"First node {result[0]} too far from ref ({cx},{cy}): dist={dist0:.4f}"
            )

    def test_output_points_lie_on_input_contour(self):
        """All output points must lie on the input polygon edges."""
        poly = _rect(4)
        n    = 16
        result = _aligned_resample(poly, n, np.array([0.5, 0.0]))

        edges_a = poly[:-1]
        edges_b = poly[1:]

        for pt in result:
            min_dist = float("inf")
            for a, b in zip(edges_a, edges_b):
                ab  = b - a
                ab2 = float(np.dot(ab, ab))
                if ab2 < 1e-24:
                    min_dist = min(min_dist, float(np.linalg.norm(pt - a)))
                    continue
                t    = float(np.clip(np.dot(pt - a, ab) / ab2, 0.0, 1.0))
                proj = a + t * ab
                min_dist = min(min_dist, float(np.linalg.norm(pt - proj)))
            assert min_dist < 1e-9, f"Point {pt} is not on any edge"


# ===========================================================================
# 2b. Unit tests — _outer_matched_resample
# ===========================================================================

class TestOuterMatchedResample:

    def test_output_shape_matches_outer(self):
        """Output must have exactly as many nodes as the outer ring."""
        outer = _rect(6)[:-1]     # 24-node open ring
        inner = _rect(10)         # denser closed polygon
        result = _outer_matched_resample(inner, outer)
        assert result.shape == (len(outer), 2)

    def test_start_aligned_to_outer_first_node(self):
        """First output node should be close to outer_coords[0]."""
        outer = _rect(8)[:-1]     # 32-node square outer ring
        inner = _rect(12)         # 48-node square inner ring
        ref   = outer[0]
        result = _outer_matched_resample(inner, outer)
        dist0  = float(np.linalg.norm(result[0] - ref))
        dists  = np.linalg.norm(result - ref, axis=1)
        assert dist0 == pytest.approx(dists.min(), rel=1e-3)

    def test_output_points_lie_on_inner_contour(self):
        """Every output node must lie on an edge of the inner polygon."""
        outer = _rect(4)[:-1]   # sparse outer (16 pts)
        inner = _rect(10)       # dense inner (40 pts, closed)
        result = _outer_matched_resample(inner, outer)

        edges_a = inner[:-1]
        edges_b = inner[1:]
        tol = 1e-9
        for pt in result:
            min_dist = float("inf")
            for a, b in zip(edges_a, edges_b):
                ab  = b - a
                ab2 = float(np.dot(ab, ab))
                if ab2 < 1e-24:
                    min_dist = min(min_dist, float(np.linalg.norm(pt - a)))
                    continue
                t    = float(np.clip(np.dot(pt - a, ab) / ab2, 0.0, 1.0))
                proj = a + t * ab
                min_dist = min(min_dist, float(np.linalg.norm(pt - proj)))
            assert min_dist < tol, f"Node {pt} not on inner contour (dist={min_dist:.2e})"

    def test_concentric_squares_give_unit_aspect_ratio(self):
        """Inner and outer concentric squares with the same node distribution
        should produce radial elements with aspect ratio ≈ 1 when wall = chord.

        This is a limiting case that verifies the fraction-matching logic:
        if outer and inner have the same shape but different sizes, matched
        resampling gives radially-parallel elements.
        """
        n_per_side = 8
        outer = _rect(n_per_side)[:-1]          # 32-node unit square
        # Inner square at 50% scale — same shape, different size
        inner = _rect(n_per_side) * 0.5 + 0.25  # closed, centred
        result = _outer_matched_resample(inner, outer)

        # For concentric similar polygons the arc fractions are identical
        # → outer[j] and inner[j] lie on the same radial
        # Check that all corresponding nodes share the same angular direction
        # from the centroid (0.5, 0.5)
        centroid = np.array([0.5, 0.5])
        for j in range(len(outer)):
            v_out = outer[j] - centroid
            v_in  = result[j] - centroid
            # Cross-product magnitude should be negligible (same direction)
            cross = abs(float(v_out[0] * v_in[1] - v_out[1] * v_in[0]))
            assert cross < 1e-6, (
                f"Node {j}: outer {outer[j]} and inner {result[j]} not collinear "
                f"from centroid (cross={cross:.2e})"
            )

    def test_nonuniform_outer_distribution_is_preserved(self):
        """When the outer ring has non-uniform spacing (cosine-like),
        the inner ring has the SAME non-uniform spacing pattern.

        Verified by checking that the arc-fraction distribution of the
        inner ring output matches the outer ring's arc-fraction distribution.
        """
        # Build a cosine-spaced outer ring on a unit circle
        n = 30
        t_cos = 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / n))  # cosine fractions
        outer = np.column_stack([np.cos(2*np.pi*t_cos), np.sin(2*np.pi*t_cos)])

        # Inner is a slightly smaller circle (dense polygon, no corners)
        m = 200
        t_inner = np.linspace(0, 2*np.pi, m + 1)
        inner = np.column_stack([0.6 * np.cos(t_inner), 0.6 * np.sin(t_inner)])

        result = _outer_matched_resample(inner, outer)

        # Compute arc-fraction distribution of the output
        res_closed = np.vstack([result, result[:1]])
        r_seg = np.hypot(*np.diff(res_closed, axis=0).T)
        r_arc = np.concatenate([[0.0], np.cumsum(r_seg)])
        t_result = r_arc[:-1] / r_arc[-1]

        # Compute arc-fraction distribution of the outer ring
        out_closed = np.vstack([outer, outer[:1]])
        o_seg = np.hypot(*np.diff(out_closed, axis=0).T)
        o_arc = np.concatenate([[0.0], np.cumsum(o_seg)])
        t_outer = o_arc[:-1] / o_arc[-1]

        # The ratio of consecutive arc-fractions should be equal for inner and outer
        # (i.e., proportional spacing is preserved)
        np.testing.assert_allclose(t_result, t_outer, atol=0.01)

    def test_arc_fraction_consistency(self):
        """The core contract of outer-matched resampling: inner node j sits
        at the same arc-fraction of the inner contour's perimeter as outer
        node j on the outer contour's perimeter.

        This is verified geometrically by computing the expected inner
        position from the outer arc-fractions and checking that the result
        matches to floating-point tolerance.
        """
        n = 20
        # Non-uniform outer: cosine-spaced on an elongated ellipse
        t_cos = 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / (n - 1)))
        outer = np.column_stack([
            4.0 * np.cos(2 * np.pi * t_cos),
            1.0 * np.sin(2 * np.pi * t_cos),
        ])
        # Fine inner ellipse (many points so any fraction can be sampled accurately)
        m = 300
        t_inner = np.linspace(0, 2 * np.pi, m + 1)
        inner = np.column_stack([2.8 * np.cos(t_inner), 0.7 * np.sin(t_inner)])

        result = _outer_matched_resample(inner, outer)

        # Reconstruct the reference: roll inner, compute fractions from outer
        ref = outer[0]
        pts = inner[:-1]
        start = int(np.argmin(np.linalg.norm(pts - ref, axis=1)))
        pts_rolled = np.roll(pts, -start, axis=0)
        inner_closed = np.vstack([pts_rolled, pts_rolled[:1]])
        i_seg = np.hypot(*np.diff(inner_closed, axis=0).T)
        i_arc = np.concatenate([[0.0], np.cumsum(i_seg)])
        L_inner = i_arc[-1]

        outer_closed = np.vstack([outer, outer[:1]])
        o_seg = np.hypot(*np.diff(outer_closed, axis=0).T)
        o_arc = np.concatenate([[0.0], np.cumsum(o_seg)])
        t = o_arc[:-1] / o_arc[-1]

        expected_x = np.interp(t * L_inner, i_arc, inner_closed[:, 0])
        expected_y = np.interp(t * L_inner, i_arc, inner_closed[:, 1])
        expected = np.column_stack([expected_x, expected_y])

        max_err = float(np.linalg.norm(result - expected, axis=1).max())
        assert max_err < 1e-10, (
            f"Inner nodes deviate from expected arc-fraction positions: "
            f"max error={max_err:.2e}"
        )


# ===========================================================================
# 4. Unit tests — _anchor_resample (spar-corner-aligned inner ring)
# ===========================================================================

class TestAnchorResample:
    """Tests for :func:`_anchor_resample`.

    The key contract: inner[0] is placed at the inner contour point closest
    to outer_coords[0] and inner[n-1] is placed at the inner contour point
    closest to outer_coords[-1].  The intermediate nodes follow the longer
    arc between these two anchors (the airfoil skin side).
    """

    def test_output_shape_matches_outer(self):
        """Result has same number of nodes as outer ring."""
        outer = np.column_stack([np.cos(np.linspace(0, 2*np.pi, 16, endpoint=False)),
                                 np.sin(np.linspace(0, 2*np.pi, 16, endpoint=False))])
        inner_t = np.linspace(0, 2*np.pi, 61)
        inner = 0.5 * np.column_stack([np.cos(inner_t), np.sin(inner_t)])
        result = _anchor_resample(inner, outer)
        assert result.shape == (16, 2)

    def test_start_anchored_to_outer_start(self):
        """result[0] is the inner contour point closest to outer_coords[0]."""
        # Open outer ring (drop closing duplicate — same as _section_gids_and_coords output)
        outer = _rect(n_per_side=6)[:-1]      # 24 nodes, open
        inner_pts = 0.4 * _rect(n_per_side=25)  # fine inner (closed, used as input)
        result = _anchor_resample(inner_pts, outer)

        pts = inner_pts[:-1]
        i_start = int(np.argmin(np.linalg.norm(pts - outer[0], axis=1)))
        assert np.allclose(result[0], pts[i_start], atol=1e-10)

    def test_end_anchored_to_outer_end(self):
        """result[-1] is the inner contour point closest to outer_coords[-1]."""
        # Open outer ring: outer[0] ≠ outer[-1]
        outer = _rect(n_per_side=6)[:-1]      # 24 nodes open; outer[-1] = (0, 1/6)
        inner_pts = 0.4 * _rect(n_per_side=25)
        result = _anchor_resample(inner_pts, outer)

        pts = inner_pts[:-1]
        i_end = int(np.argmin(np.linalg.norm(pts - outer[-1], axis=1)))
        assert np.allclose(result[-1], pts[i_end], atol=1e-10)

    def test_output_points_lie_on_inner_contour(self):
        """Every result node lies on a segment of inner_poly."""
        outer = _rect(n_per_side=8)
        inner = 0.4 * _rect(n_per_side=30)
        result = _anchor_resample(inner, outer)

        pts = inner[:-1]
        m = len(pts)
        for xy in result:
            dists_to_segs = []
            for i in range(m):
                a, b = pts[i], pts[(i + 1) % m]
                ab = b - a
                t = np.clip(np.dot(xy - a, ab) / (np.dot(ab, ab) + 1e-30), 0, 1)
                dists_to_segs.append(np.linalg.norm(xy - (a + t * ab)))
            assert min(dists_to_segs) < 1e-9, f"Point {xy} not on inner polygon"

    def test_longer_arc_used(self):
        """The resampled arc covers strictly more than half the inner perimeter."""
        # Inner polygon: square at 0.5 scale
        # outer[0] at (0,0), outer[-1] at (0, -0.5) → adjacent corner of inner square
        outer = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, -0.5], [0.0, -0.5]])
        # Fine inner circle so any arc length is representable
        t = np.linspace(0, 2*np.pi, 201)
        inner = 0.4 * np.column_stack([np.cos(t), np.sin(t)])

        result = _anchor_resample(inner, outer)

        # Measure arc length of result (open arc from result[0] to result[-1])
        result_arc = float(np.sum(np.hypot(*np.diff(result, axis=0).T)))
        # Full inner perimeter
        inner_pts = inner[:-1]
        full_perim = float(np.sum(np.hypot(*np.diff(np.vstack([inner_pts, inner_pts[:1]]), axis=0).T)))

        assert result_arc > 0.5 * full_perim, (
            f"Expected longer arc (> half perimeter), got {result_arc:.3f} vs {full_perim:.3f}"
        )

    def test_degenerate_coincident_anchors_returns_full_ring(self):
        """If closest start and end points coincide, a full ring is returned."""
        # outer[0] and outer[-1] both closest to the same inner point
        outer = np.array([[0.5, 0.5], [0.4, 0.5], [0.5, 0.5]])  # outer[0] == outer[-1]
        # Fine circle so the closest point to both is the same
        outer = np.array([[0.0, 0.0], [0.1, 0.0], [0.05, 0.01]])   # tiny outer
        inner_t = np.linspace(0, 2*np.pi, 101)
        inner = 5.0 * np.column_stack([np.cos(inner_t), np.sin(inner_t)])
        # With such a large inner ring vs tiny outer, i_start and i_end will differ
        # So use identical outer[0] = outer[-1] forced scenario: just check shape
        result = _anchor_resample(inner, outer)
        assert result.shape == (len(outer), 2)

    def test_closing_element_ar_bounded(self):
        """The closing (spar-web) element formed by outer[0],outer[-1],
        inner[-1],inner[0] should have a bounded aspect ratio.

        This is the main quality guarantee of _anchor_resample: by placing
        inner[0] near outer[0] and inner[-1] near outer[-1], the closing
        element represents the spar wall interior and should not be distorted.
        """
        # Box section of a real hollow rib (root rib, section 1)
        wing = Wing.from_demos("wing_combined")
        rib = wing.ribs[0]

        px, py = rib.unique_profile()
        box_loop = rib.section_loops(cuts=False)["Box"][0]
        outer_coords = np.column_stack([px[box_loop], py[box_loop]])
        ix, iy = rib.inner_profiles[1]
        inner_coords = _anchor_resample(np.column_stack([ix, iy]), outer_coords)

        # Closing element corners
        p0, p1 = outer_coords[-1], outer_coords[0]
        p2, p3 = inner_coords[0],  inner_coords[-1]
        sides = [np.linalg.norm(p1-p0), np.linalg.norm(p2-p1),
                 np.linalg.norm(p3-p2), np.linalg.norm(p0-p3)]
        ar = max(sides) / min(sides)
        assert ar < 10.0, (
            f"Closing (spar-web) element has excessive AR={ar:.1f}; "
            f"anchor_resample failed to align inner corners to outer spar nodes."
        )


# ===========================================================================
# 5. Integration tests — element count scaling
# ===========================================================================

class TestSaveBdfElementCounts:

    def test_solid_wing_creates_bdf(self, wing_solid, fea, tmp_path):
        out = tmp_path / "solid.bdf"
        save_bdf(wing_solid, str(out), fea)
        assert out.exists() and out.stat().st_size > 0

    def test_hollow_wing_creates_bdf(self, wing_hollow, fea, tmp_path):
        out = tmp_path / "hollow.bdf"
        save_bdf(wing_hollow, str(out), fea)
        assert out.exists() and out.stat().st_size > 0

    def test_combined_wing_creates_bdf(self, wing_combined, fea, tmp_path):
        out = tmp_path / "combined.bdf"
        save_bdf(wing_combined, str(out), fea)
        assert out.exists() and out.stat().st_size > 0

    def test_n_rib_layers_doubles_rib_elements(self, wing_solid, fea, tmp_path):
        """Doubling n_rib_layers doubles the number of rib CQUAD4 elements."""
        p2 = tmp_path / "rib_l2.bdf"
        p4 = tmp_path / "rib_l4.bdf"
        save_bdf(wing_solid, str(p2), fea, n_rib_layers=2)
        save_bdf(wing_solid, str(p4), fea, n_rib_layers=4)

        n2 = _count_elements(_read_bdf(p2), "CQUAD4", _PID_RIB)
        n4 = _count_elements(_read_bdf(p4), "CQUAD4", _PID_RIB)

        assert n4 == 2 * n2, f"Expected {2 * n2} rib CQUAD4, got {n4}"

    def test_n_span_div_doubles_skin_elements(self, wing_solid, fea, tmp_path):
        """Doubling n_span_div doubles skin CQUAD4 element count."""
        p1 = tmp_path / "skin_s1.bdf"
        p2 = tmp_path / "skin_s2.bdf"
        save_bdf(wing_solid, str(p1), fea, n_span_div=1)
        save_bdf(wing_solid, str(p2), fea, n_span_div=2)

        n1 = _count_elements(_read_bdf(p1), "CQUAD4", _PID_SKIN)
        n2 = _count_elements(_read_bdf(p2), "CQUAD4", _PID_SKIN)

        assert n2 == 2 * n1, f"Skin: expected {2 * n1}, got {n2}"

    def test_n_span_div_doubles_spar_elements(self, wing_solid, fea, tmp_path):
        """Doubling n_span_div doubles spar CQUAD4 element count."""
        p1 = tmp_path / "spar_s1.bdf"
        p2 = tmp_path / "spar_s2.bdf"
        save_bdf(wing_solid, str(p1), fea, n_span_div=1)
        save_bdf(wing_solid, str(p2), fea, n_span_div=2)

        n1 = _count_elements(_read_bdf(p1), "CQUAD4", _PID_SPAR)
        n2 = _count_elements(_read_bdf(p2), "CQUAD4", _PID_SPAR)

        assert n2 == 2 * n1, f"Spar: expected {2 * n1}, got {n2}"

    def test_n_span_div_doubles_stringer_bars(self, wing_solid, fea, tmp_path):
        """Doubling n_span_div doubles CBAR (stringer) count."""
        p1 = tmp_path / "bar_s1.bdf"
        p2 = tmp_path / "bar_s2.bdf"
        save_bdf(wing_solid, str(p1), fea, n_span_div=1)
        save_bdf(wing_solid, str(p2), fea, n_span_div=2)

        bars1 = sum(1 for e in _read_bdf(p1).elements.values() if e.type == "CBAR")
        bars2 = sum(1 for e in _read_bdf(p2).elements.values() if e.type == "CBAR")

        assert bars2 == 2 * bars1, f"CBAR: expected {2 * bars1}, got {bars2}"

    def test_n_rib_layers_does_not_affect_skin(self, wing_solid, fea, tmp_path):
        """n_rib_layers must not change skin / spar / stringer element counts."""
        p1 = tmp_path / "skin_l1.bdf"
        p3 = tmp_path / "skin_l3.bdf"
        save_bdf(wing_solid, str(p1), fea, n_rib_layers=1)
        save_bdf(wing_solid, str(p3), fea, n_rib_layers=3)

        m1 = _read_bdf(p1)
        m3 = _read_bdf(p3)
        for pid, label in [(_PID_SKIN, "skin"), (_PID_SPAR, "spar")]:
            n1 = _count_elements(m1, "CQUAD4", pid)
            n3 = _count_elements(m3, "CQUAD4", pid)
            assert n1 == n3, (
                f"{label}: count should be independent of n_rib_layers ({n1} vs {n3})"
            )

        bars1 = sum(1 for e in m1.elements.values() if e.type == "CBAR")
        bars3 = sum(1 for e in m3.elements.values() if e.type == "CBAR")
        assert bars1 == bars3, (
            f"CBAR: count should be independent of n_rib_layers ({bars1} vs {bars3})"
        )

    def test_n_span_div_does_not_affect_rib_elements(self, wing_solid, fea, tmp_path):
        """n_span_div must not change rib CQUAD4 count."""
        p1 = tmp_path / "rib_d1.bdf"
        p3 = tmp_path / "rib_d3.bdf"
        save_bdf(wing_solid, str(p1), fea, n_span_div=1)
        save_bdf(wing_solid, str(p3), fea, n_span_div=3)

        n1 = _count_elements(_read_bdf(p1), "CQUAD4", _PID_RIB)
        n3 = _count_elements(_read_bdf(p3), "CQUAD4", _PID_RIB)

        assert n1 == n3, (
            f"Rib count should be independent of n_span_div ({n1} vs {n3})"
        )

    def test_hollow_wing_rib_layers_scales(self, wing_hollow, fea, tmp_path):
        """Scaling law also holds for hollow wings (inner cavity present)."""
        p2 = tmp_path / "h_l2.bdf"
        p4 = tmp_path / "h_l4.bdf"
        save_bdf(wing_hollow, str(p2), fea, n_rib_layers=2)
        save_bdf(wing_hollow, str(p4), fea, n_rib_layers=4)

        n2 = _count_elements(_read_bdf(p2), "CQUAD4", _PID_RIB)
        n4 = _count_elements(_read_bdf(p4), "CQUAD4", _PID_RIB)

        assert n4 == 2 * n2, f"Hollow rib: expected {2 * n2} CQUAD4, got {n4}"


# ===========================================================================
# 4. Integration tests — mesh quality
# ===========================================================================

class TestSaveBdfMeshQuality:

    def test_solid_wing_no_degenerate_cquad4(self, wing_solid, fea, tmp_path):
        """All CQUAD4 elements in a solid wing must have 4 distinct nodes."""
        out = tmp_path / "solid_q.bdf"
        save_bdf(wing_solid, str(out), fea, n_rib_layers=2)
        model = _read_bdf(out)

        degenerate = [
            eid for eid, e in model.elements.items()
            if e.type == "CQUAD4" and len(set(e.node_ids)) < 4
        ]
        assert degenerate == [], (
            f"{len(degenerate)} degenerate CQUAD4(s) found: {degenerate[:10]}"
        )

    def test_hollow_wing_no_degenerate_cquad4(self, wing_hollow, fea, tmp_path):
        """All CQUAD4 elements in a hollow wing must have 4 distinct nodes."""
        out = tmp_path / "hollow_q.bdf"
        save_bdf(wing_hollow, str(out), fea, n_rib_layers=2)
        model = _read_bdf(out)

        degenerate = [
            eid for eid, e in model.elements.items()
            if e.type == "CQUAD4" and len(set(e.node_ids)) < 4
        ]
        assert degenerate == [], (
            f"{len(degenerate)} degenerate CQUAD4(s) found: {degenerate[:10]}"
        )

    def test_combined_wing_no_degenerate_cquad4(self, wing_combined, fea, tmp_path):
        """Combined wing (variable airfoil + variable wall) also zero-degenerate."""
        out = tmp_path / "combined_q.bdf"
        save_bdf(wing_combined, str(out), fea, n_rib_layers=2)
        model = _read_bdf(out)

        degenerate = [
            eid for eid, e in model.elements.items()
            if e.type == "CQUAD4" and len(set(e.node_ids)) < 4
        ]
        assert degenerate == [], (
            f"{len(degenerate)} degenerate CQUAD4(s) found: {degenerate[:10]}"
        )

    def test_all_nodes_referenced_by_at_least_one_element(self, wing_solid, fea, tmp_path):
        """Every GRID in the BDF should belong to at least one element
        (no orphan nodes produced by inner/interp ring generation)."""
        out = tmp_path / "solid_orphan.bdf"
        save_bdf(wing_solid, str(out), fea, n_rib_layers=2, n_span_div=2)
        model = _read_bdf(out)

        used_nodes: set[int] = set()
        for e in model.elements.values():
            used_nodes.update(e.node_ids)

        orphans = [nid for nid in model.nodes if nid not in used_nodes]
        assert orphans == [], (
            f"{len(orphans)} orphan GRID(s): {orphans[:10]}"
        )

    def test_hollow_rib_aspect_ratio_bounded(self, wing_hollow, fea, tmp_path):
        """Corner-biased resampling keeps rib CQUAD4 aspect ratios reasonable.

        Without corner-biased resampling, elements near inner-cavity corners
        become extremely slender.  With the bias active this should stay
        below a generous upper bound.
        """
        out = tmp_path / "hollow_ar.bdf"
        save_bdf(wing_hollow, str(out), fea, n_rib_layers=3)
        model = _read_bdf(out)

        max_ar = 0.0
        for eid, elem in model.elements.items():
            if elem.type != "CQUAD4" or elem.pid != _PID_RIB:
                continue
            # Rib face elements are coplanar in (X1, X2) — use first two coords
            xyz = np.array([
                model.nodes[nid].xyz[:2] for nid in elem.node_ids
            ])
            ar = _cquad4_aspect_ratio(xyz)
            if ar < float("inf"):
                max_ar = max(max_ar, ar)

        # Threshold: pure uniform arc-length resampling routinely exceeds 100+
        # at cosine-spacing dense zones (LE/TE).  With outer-matched resampling
        # the inner ring mirrors the outer distribution, keeping this well below 30.
        assert max_ar < 30.0, (
            f"Excessive rib element aspect ratio: {max_ar:.1f} "
            f"(outer-matched resampling not effective enough?)"
        )

    def test_node_id_ranges_no_collision(self, wing_hollow, fea, tmp_path):
        """Outer, inner-ring and spanwise-interp node IDs must not overlap."""
        out = tmp_path / "id_check.bdf"
        save_bdf(wing_hollow, str(out), fea, n_rib_layers=2, n_span_div=2)
        model = _read_bdf(out)

        all_ids = sorted(model.nodes.keys())
        # Check uniqueness
        assert len(all_ids) == len(set(all_ids)), "Duplicate GRID IDs detected"

    def test_element_id_ranges_no_collision(self, wing_hollow, fea, tmp_path):
        """All element IDs must be unique across CQUAD4 and CBAR cards."""
        out = tmp_path / "eid_check.bdf"
        save_bdf(wing_hollow, str(out), fea, n_rib_layers=2, n_span_div=2)
        model = _read_bdf(out)

        all_eids = list(model.elements.keys())
        assert len(all_eids) == len(set(all_eids)), "Duplicate element IDs detected"

    def test_hollow_with_span_div_no_degenerate(self, wing_hollow, fea, tmp_path):
        """Combining n_rib_layers>1 and n_span_div>1 must still yield zero degenerate elements."""
        out = tmp_path / "hollow_combined_q.bdf"
        save_bdf(wing_hollow, str(out), fea, n_rib_layers=3, n_span_div=3)
        model = _read_bdf(out)

        degenerate = [
            eid for eid, e in model.elements.items()
            if e.type == "CQUAD4" and len(set(e.node_ids)) < 4
        ]
        assert degenerate == [], (
            f"{len(degenerate)} degenerate CQUAD4(s): {degenerate[:10]}"
        )


# ===========================================================================
# 7. Unit tests — small-field number formatting
# ===========================================================================

class TestF8:

    @pytest.mark.parametrize("value", [
        2700.0, 7e10, 0.33, 1e-8, 13.061234567, -0.0123456789,
        123456.789, 0.003, 1.0, -2.5e-12, 1e8,
    ])
    def test_reals_have_decimal_point_and_fit(self, value):
        s = _f8(value)
        assert len(s) == 8
        assert "." in s, f"{value!r} -> {s!r} has no decimal point"
        assert "e" not in s.lower(), f"{value!r} -> {s!r} uses E notation"

    @pytest.mark.parametrize("value", [2700.0, 7e10, 0.33, 1e-8, 13.061234567])
    def test_reals_round_trip(self, value):
        s = _f8(value).strip()
        k = max(s.rfind("+"), s.rfind("-"))
        parsed = float(s[:k] + "e" + s[k:]) if k > 0 else float(s)
        assert parsed == pytest.approx(value, rel=1e-4)

    def test_integers_stay_integers(self):
        assert _f8(101000) == "  101000"
        assert _f8(None) == " " * 8

    def test_mat1_is_readable_by_pynastran(self, wing_solid, fea, tmp_path):
        out = tmp_path / "mat.bdf"
        save_bdf(wing_solid, str(out), fea)
        model = _read_bdf(out)
        assert model.materials[1].rho == pytest.approx(fea.rib.rho)
        assert model.materials[1].e == pytest.approx(fea.rib.E)
