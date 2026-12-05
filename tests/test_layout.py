"""Tests for structural layout options: rib stations, exact structural
stations and inner cuts defined in x/c."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from perfilador import FEAProperties, Wing, WingConfig, build_fe_model, save_ses

SPAN = 12.0
BASE = dict(
    span=SPAN,
    spar_positions=[0.2, 0.65],
    stringer_positions=[0.35, 0.5],
    chord_distribution=([0, 4.0, SPAN], [4.0, 3.0, 1.5]),
    offset_distribution=([0, SPAN], [0.0, 2.0]),
    twist_distribution=([0, SPAN], [0.0, -0.03]),
    elevation_distribution=([0, SPAN], [0.0, 0.6]),
    airfoil="2412",
    n_skin_points=30,
    point_spacing="cosine",
)


# ---------------------------------------------------------------------------
# Rib stations
# ---------------------------------------------------------------------------

class TestRibStations:
    STATIONS = [0.0, 1.5, 4.0, 7.0, 12.0]

    def test_ribs_at_given_stations(self):
        w = Wing(rib_stations=self.STATIONS, **BASE)
        assert w.n_ribs == 5
        assert [r.span_position for r in w.ribs] == self.STATIONS

    def test_n_ribs_derived_and_checked(self):
        assert WingConfig(rib_stations=self.STATIONS, **BASE).n_ribs == 5
        assert WingConfig(rib_stations=self.STATIONS, n_ribs=5, **BASE).n_ribs == 5
        with pytest.raises(ValueError, match="does not match"):
            WingConfig(rib_stations=self.STATIONS, n_ribs=4, **BASE)

    @pytest.mark.parametrize("bad", [[0.0], [0.0, 3.0, 3.0], [0.0, 5.0, 2.0], [-1.0, 5.0], [0.0, 13.0]])
    def test_invalid_stations(self, bad):
        with pytest.raises(ValueError, match="rib_stations"):
            WingConfig(rib_stations=bad, **BASE)

    def test_missing_rib_definition(self):
        with pytest.raises(ValueError, match="n_ribs"):
            WingConfig(**BASE)

    def test_even_spacing_unchanged(self):
        w = Wing(n_ribs=4, **BASE)
        assert np.allclose([r.span_position for r in w.ribs], np.linspace(0, SPAN, 4))
        assert w.config.rib_stations is None

    def test_round_trip_and_exports(self, tmp_path):
        w = Wing(rib_stations=self.STATIONS, **BASE)
        w2 = Wing.from_dict(w.to_dict())
        assert [r.span_position for r in w2.ribs] == self.STATIONS
        save_ses(w, str(tmp_path / "w.ses"))
        model = build_fe_model(w, FEAProperties())
        zs = {round(n.xyz[2], 9) for n in model.select_nodes(component="rib_outer")}
        assert zs == set(self.STATIONS)

    def test_replace_to_even_spacing(self):
        cfg = WingConfig(rib_stations=self.STATIONS, **BASE)
        cfg2 = dataclasses.replace(cfg, rib_stations=None, n_ribs=8)
        assert cfg2.n_ribs == 8 and cfg2.rib_stations is None


# ---------------------------------------------------------------------------
# Exact structural stations
# ---------------------------------------------------------------------------

def _snap_errors(rib, ids, vertices) -> list[float]:
    px, py = rib.profile
    ps = rib.ids.point_start
    return [float(np.hypot(px[i - ps] - x, py[i - ps] - y))
            for i, x, y in zip(ids, *vertices)]


class TestExactStructureStations:
    def test_spars_and_stringers_land_on_nodes(self):
        w = Wing(n_ribs=4, exact_structure_stations=True, **BASE)
        for rib in w.ribs:
            assert max(_snap_errors(rib, rib.spar_ids, rib.spar_vertices)) < 1e-12
            assert max(_snap_errors(rib, rib.stringer_ids, rib.stringer_vertices)) < 1e-12

    def test_legacy_snapping_is_approximate(self):
        w = Wing(n_ribs=4, **BASE)
        assert max(_snap_errors(w.ribs[0], w.ribs[0].spar_ids, w.ribs[0].spar_vertices)) > 1e-3

    def test_min_spacing_respected_around_inserted_stations(self):
        w = Wing(n_ribs=4, exact_structure_stations=True, min_point_spacing=0.02, **BASE)
        xs = w._x_stations
        min_chord = 1.5
        gaps = np.diff(xs) * min_chord
        structural = set(w.config.structure_xc())
        for x0, x1, gap in zip(xs, xs[1:], gaps):
            if x0 in structural or x1 in structural:
                assert gap >= 0.02 - 1e-12 or (x0 in structural and x1 in structural)

    def test_round_trip(self):
        w = Wing(n_ribs=4, exact_structure_stations=True, **BASE)
        w2 = Wing.from_dict(w.to_dict())
        assert w2.config.exact_structure_stations
        assert np.allclose(w.ribs[1].profile, w2.ribs[1].profile)


# ---------------------------------------------------------------------------
# Inner cuts in x/c
# ---------------------------------------------------------------------------

class TestInnerCutsXC:
    def test_cut_ends_at_requested_chord_positions(self):
        w = Wing(n_ribs=4, inner_cuts_xc=[(0.08, 0.12)],
                 exact_structure_stations=True, **BASE)
        from perfilador.geometry import transform_airfoil_points

        for rib in w.ribs:
            le = rib.section_loops()["LE"]
            assert len(le) == 2
            k_up, k_lo = sorted({le[0][0], le[0][-1]})
            assert k_up < rib.n_skin_points <= k_lo  # one node per surface
            px, py = rib.unique_profile()
            # Expected nodes: upper surface at x/c=0.08, lower at x/c=0.12
            ux, uy = transform_airfoil_points(rib.airfoil, np.array([0.08]), rib.twist,
                                              rib.chord, rib.offset, rib.elevation)
            lx, ly = transform_airfoil_points(rib.airfoil, np.array([0.12]), rib.twist,
                                              rib.chord, rib.offset, rib.elevation)
            assert np.allclose([px[k_up], py[k_up]], [ux[0], uy[0]], atol=1e-12)
            assert np.allclose([px[k_lo], py[k_lo]], [lx[1], ly[1]], atol=1e-12)

    def test_independent_of_resolution(self):
        """The same x/c cut stays at the same physical place when the skin
        resolution changes (local indices would move)."""
        pts = []
        for n_sp in (30, 45):
            w = Wing(n_ribs=3, inner_cuts_xc=[(0.1, 0.1)], exact_structure_stations=True,
                     **{**BASE, "n_skin_points": n_sp})
            rib = w.ribs[0]
            le = rib.section_loops()["LE"]
            a, b = le[0][0], le[0][-1]
            px, py = rib.unique_profile()
            pts.append(sorted([(round(px[a], 9), round(py[a], 9)),
                               (round(px[b], 9), round(py[b], 9))]))
        assert pts[0] == pts[1]

    def test_per_rib_dict(self):
        w = Wing(n_ribs=4, inner_cuts_xc={0: [(0.1, 0.1)], 2: [(0.4, 0.45)]}, **BASE)
        assert w.ribs[0].cut_sections is not None
        assert w.ribs[1].cut_sections is None
        assert len(w.ribs[2].section_loops()["Box"]) == 2

    def test_validation(self):
        with pytest.raises(ValueError, match="not both"):
            WingConfig(n_ribs=3, inner_cuts=[(2, 40)], inner_cuts_xc=[(0.1, 0.1)], **BASE)
        with pytest.raises(ValueError, match=r"\(0, 1\)"):
            WingConfig(n_ribs=3, inner_cuts_xc=[(0.0, 0.1)], **BASE)
        with pytest.raises(ValueError, match="cut_wall_thickness"):
            WingConfig(n_ribs=3, inner_cuts_xc=[(0.1, 0.1)],
                       wall_thickness=[0.01, 0.01, 0.01], **BASE)

    def test_meshed_and_round_trip(self, tmp_path):
        w = Wing(n_ribs=4, inner_cuts_xc=[(0.08, 0.12)], cut_wall_thickness=[0.02, 0.03, 0.02],
                 exact_structure_stations=True, **BASE)
        w2 = Wing.from_dict(w.to_dict())
        assert w2.config.inner_cuts_xc == [(0.08, 0.12)]
        model = build_fe_model(w, FEAProperties())
        assert {e.tags["sub"] for e in model.select(component="rib", rib=0, section="LE")} == {0, 1}
        save_ses(w, str(tmp_path / "xc.ses"))
