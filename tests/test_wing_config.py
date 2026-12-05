"""Tests for WingConfig validation and Wing.from_config factory.

Covers:
- All ValueError cases in WingConfig.__post_init__
- Wing.from_config produces the same geometry as Wing(**kwargs)
- Wing constructed via from_dict / from_demos exposes a .config attribute
"""
from __future__ import annotations

import numpy as np
import pytest

from perfilador import NACAAirfoil, Wing, WingConfig


# ---------------------------------------------------------------------------
# Shared minimal valid kwargs (used as base for invalid-input tests)
# ---------------------------------------------------------------------------
_SPAN = 10.0
_BASE = dict(
    span=_SPAN,
    n_ribs=3,
    spar_positions=[0.25, 0.60],
    stringer_positions=[0.10, 0.40, 0.70],
    chord_distribution=([0.0, _SPAN], [4.0, 1.5]),
    offset_distribution=([0.0, _SPAN], [0.0, 2.0]),
    twist_distribution=([0.0, _SPAN], [0.0, 0.0]),
    elevation_distribution=([0.0, _SPAN], [0.0, 0.0]),
    airfoil=NACAAirfoil("2412"),
)


def _make(**overrides) -> WingConfig:
    """Return a WingConfig built from _BASE, with *overrides* applied."""
    kwargs = {**_BASE, **overrides}
    return WingConfig(**kwargs)


# ---------------------------------------------------------------------------
# Positive: valid config constructs without error
# ---------------------------------------------------------------------------

class TestWingConfigValid:
    def test_valid_config_constructs(self):
        cfg = _make()
        assert cfg.span == _SPAN
        assert cfg.n_ribs == 3

    def test_airfoil_distribution_accepted(self):
        cfg = _make(
            airfoil=None,
            airfoil_distribution={0.0: "2412", _SPAN: "0012"},
        )
        assert cfg.airfoil is None
        assert cfg.airfoil_distribution is not None

    def test_empty_stringer_positions_accepted(self):
        cfg = _make(stringer_positions=[])
        assert cfg.stringer_positions == []

    def test_single_spar_accepted(self):
        cfg = _make(spar_positions=[0.4])
        assert cfg.spar_positions == [0.4]


# ---------------------------------------------------------------------------
# Negative: geometry parameters
# ---------------------------------------------------------------------------

class TestWingConfigInvalidGeometry:
    def test_span_zero_raises(self):
        with pytest.raises(ValueError, match="span"):
            _make(span=0.0)

    def test_span_negative_raises(self):
        with pytest.raises(ValueError, match="span"):
            _make(span=-5.0)

    def test_n_ribs_one_raises(self):
        with pytest.raises(ValueError, match="n_ribs"):
            _make(n_ribs=1)

    def test_n_ribs_zero_raises(self):
        with pytest.raises(ValueError, match="n_ribs"):
            _make(n_ribs=0)


# ---------------------------------------------------------------------------
# Negative: spar positions
# ---------------------------------------------------------------------------

class TestWingConfigInvalidSparPositions:
    def test_empty_spar_positions_raises(self):
        with pytest.raises(ValueError, match="spar_positions"):
            _make(spar_positions=[])

    def test_spar_at_zero_raises(self):
        with pytest.raises(ValueError, match="spar_positions"):
            _make(spar_positions=[0.0, 0.5])

    def test_spar_at_one_raises(self):
        with pytest.raises(ValueError, match="spar_positions"):
            _make(spar_positions=[0.3, 1.0])

    def test_spar_above_one_raises(self):
        with pytest.raises(ValueError, match="spar_positions"):
            _make(spar_positions=[0.3, 1.5])

    def test_spar_unsorted_raises(self):
        with pytest.raises(ValueError, match="sorted"):
            _make(spar_positions=[0.7, 0.3])


# ---------------------------------------------------------------------------
# Negative: stringer positions
# ---------------------------------------------------------------------------

class TestWingConfigInvalidStringerPositions:
    def test_stringer_above_one_raises(self):
        with pytest.raises(ValueError, match="stringer_positions"):
            _make(stringer_positions=[0.2, 1.1])

    def test_stringer_at_zero_raises(self):
        with pytest.raises(ValueError, match="stringer_positions"):
            _make(stringer_positions=[0.0, 0.5])


# ---------------------------------------------------------------------------
# Negative: airfoil exclusivity
# ---------------------------------------------------------------------------

class TestWingConfigAirfoilExclusivity:
    def test_neither_airfoil_nor_distribution_raises(self):
        with pytest.raises(ValueError, match="airfoil"):
            _make(airfoil=None, airfoil_distribution=None)

    def test_both_airfoil_and_distribution_raises(self):
        with pytest.raises(ValueError, match="airfoil"):
            _make(
                airfoil=NACAAirfoil("2412"),
                airfoil_distribution={0.0: "2412", _SPAN: "0012"},
            )


# ---------------------------------------------------------------------------
# Negative: discretisation
# ---------------------------------------------------------------------------

class TestWingConfigInvalidDiscretisation:
    def test_n_skin_points_too_small_raises(self):
        with pytest.raises(ValueError, match="n_skin_points"):
            _make(n_skin_points=3)

    def test_invalid_point_spacing_raises(self):
        with pytest.raises(ValueError, match="point_spacing"):
            _make(point_spacing="chebyshev")

    def test_invalid_wall_thickness_kind_raises(self):
        with pytest.raises(ValueError, match="wall_thickness_kind"):
            _make(wall_thickness_kind="hermite")

    def test_invalid_cut_wall_thickness_kind_raises(self):
        with pytest.raises(ValueError, match="cut_wall_thickness_kind"):
            _make(cut_wall_thickness_kind="spline")


# ---------------------------------------------------------------------------
# Wing.from_config — factory correctness
# ---------------------------------------------------------------------------

class TestWingFromConfig:
    def test_from_config_returns_wing(self):
        cfg = _make()
        w = Wing.from_config(cfg)
        assert isinstance(w, Wing)

    def test_from_config_n_ribs(self):
        cfg = _make(n_ribs=4)
        w = Wing.from_config(cfg)
        assert len(w.ribs) == 4

    def test_from_config_matches_direct_constructor_profile(self):
        """Wing.from_config and Wing(**kwargs) must produce identical profiles."""
        cfg = _make(n_skin_points=20)
        w_cfg = Wing.from_config(cfg)
        w_dir = Wing(**{k: v for k, v in _BASE.items()}, n_skin_points=20)
        assert np.allclose(w_cfg.ribs[0].profile[0], w_dir.ribs[0].profile[0])
        assert np.allclose(w_cfg.ribs[0].profile[1], w_dir.ribs[0].profile[1])

    def test_from_config_matches_direct_constructor_spar_ids(self):
        cfg = _make(n_skin_points=20)
        w_cfg = Wing.from_config(cfg)
        w_dir = Wing(**{k: v for k, v in _BASE.items()}, n_skin_points=20)
        assert w_cfg.ribs[0].spar_ids == w_dir.ribs[0].spar_ids

    def test_from_config_sets_config_attribute(self):
        cfg = _make()
        w = Wing.from_config(cfg)
        assert isinstance(w.config, WingConfig)

    def test_wing_invalid_via_config_raises(self):
        """Passing invalid params through Wing() (not from_config) still raises."""
        with pytest.raises(ValueError):
            Wing(
                span=-1,
                n_ribs=3,
                spar_positions=[0.25, 0.60],
                stringer_positions=[0.1],
                chord_distribution=([0.0, 10.0], [4.0, 1.5]),
                offset_distribution=([0.0, 10.0], [0.0, 2.0]),
                twist_distribution=([0.0, 10.0], [0.0, 0.0]),
                elevation_distribution=([0.0, 10.0], [0.0, 0.0]),
                airfoil=NACAAirfoil("2412"),
            )


# ---------------------------------------------------------------------------
# Integration: from_dict / from_demos expose .config
# ---------------------------------------------------------------------------

class TestWingConfigIntegration:
    def test_from_demos_sets_config(self):
        w = Wing.from_demos("wing_const")
        assert isinstance(w.config, WingConfig)

    def test_from_demos_config_span_matches(self):
        w = Wing.from_demos("wing_const")
        assert w.config.span == w.span

    def test_from_dict_sets_config(self):
        cfg = _make(n_skin_points=20)
        w = Wing.from_config(cfg)
        d = w.to_dict()
        w2 = Wing.from_dict(d)
        assert isinstance(w2.config, WingConfig)

    def test_round_trip_config_span(self):
        cfg = _make(n_skin_points=20)
        w = Wing.from_config(cfg)
        d = w.to_dict()
        w2 = Wing.from_dict(d)
        assert w2.config.span == cfg.span

    def test_round_trip_profile_identical(self):
        cfg = _make(n_skin_points=20)
        w = Wing.from_config(cfg)
        w2 = Wing.from_dict(w.to_dict())
        assert np.allclose(w.ribs[0].profile[0], w2.ribs[0].profile[0])
