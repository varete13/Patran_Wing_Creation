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
