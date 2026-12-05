"""Tests for generic airfoils (coordinates, CST, blends) and their use in Wing."""
from __future__ import annotations

import numpy as np
import pytest

from perfilador import (
    BlendedAirfoil,
    CoordinateAirfoil,
    CSTAirfoil,
    FEAProperties,
    NACAAirfoil,
    Wing,
    WingConfig,
    airfoil_from_spec,
    build_fe_model,
    save_ses,
)

X = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 41)))


def _naca_selig(code: str = "0012", n: int = 161) -> tuple[np.ndarray, np.ndarray]:
    """Dense Selig-ordered contour (TE → upper → LE → lower → TE) of a NACA."""
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n)))
    xu, yu, xl, yl = NACAAirfoil(code).evaluate(x)
    return np.concatenate([xu[::-1], xl[1:]]), np.concatenate([yu[::-1], yl[1:]])


# ---------------------------------------------------------------------------
# Airfoil types
# ---------------------------------------------------------------------------

class TestCoordinateAirfoil:
    def test_matches_symmetric_naca(self):
        af = CoordinateAirfoil(*_naca_selig("0012"), name="n0012")
        _, yu, _, yl = af.evaluate(X)
        _, yu_ref, _, yl_ref = NACAAirfoil("0012").evaluate(X)
        assert np.allclose(yu, yu_ref, atol=2e-4)
        assert np.allclose(yl, yl_ref, atol=2e-4)

    def test_area_close_to_naca(self):
        af = CoordinateAirfoil(*_naca_selig("2412"))
        assert af.area == pytest.approx(NACAAirfoil("2412").area, rel=5e-3)

    def test_normalizes_chord_and_le(self):
        x, y = _naca_selig("0012")
        af = CoordinateAirfoil(2.0 * x + 1.0, 2.0 * y + 0.5)
        _, yu, _, _ = af.evaluate(np.array([0.0, 0.3, 1.0]))
        assert yu[0] == pytest.approx(0.0, abs=1e-9)
        assert yu[1] == pytest.approx(NACAAirfoil("0012").evaluate(0.3)[1], abs=2e-4)

    def test_selig_file(self, tmp_path):
        x, y = _naca_selig("2412")
        path = tmp_path / "n2412.dat"
        path.write_text("NACA 2412\n" + "\n".join(f"{a:.6f} {b:.6f}" for a, b in zip(x, y)))
        af = CoordinateAirfoil.from_file(path)
        assert af.designation == "NACA 2412"
        assert af.area == pytest.approx(NACAAirfoil("2412").area, rel=5e-3)

    def test_lednicer_file(self, tmp_path):
        x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, 81)))
        _, yu, _, yl = NACAAirfoil("0012").evaluate(x)
        rows = [f"{len(x)}. {len(x)}.", ""]
        rows += [f"{a:.6f} {b:.6f}" for a, b in zip(x, yu)] + [""]
        rows += [f"{a:.6f} {b:.6f}" for a, b in zip(x, yl)]
        path = tmp_path / "led.dat"
        path.write_text("NACA 0012 LEDNICER\n" + "\n".join(rows))
        af = CoordinateAirfoil.from_file(path)
        _, yu2, _, yl2 = af.evaluate(X)
        _, yu_ref, _, yl_ref = NACAAirfoil("0012").evaluate(X)
        assert np.allclose(yu2, yu_ref, atol=1e-5) and np.allclose(yl2, yl_ref, atol=1e-5)

    def test_spec_round_trip(self):
        af = CoordinateAirfoil(*_naca_selig("4412"), name="n4412")
        af2 = airfoil_from_spec(af.to_spec())
        assert np.allclose(np.array(af.evaluate(X)), np.array(af2.evaluate(X)))
        assert af2.designation == "n4412"


class TestCSTAirfoil:
    def test_symmetric_weights_give_symmetric_profile(self):
        af = CSTAirfoil([0.17, 0.15, 0.16], [-0.17, -0.15, -0.16])
        _, yu, _, yl = af.evaluate(X)
        assert np.allclose(yu, -yl)
        assert yu[0] == 0.0 and yu[-1] == pytest.approx(0.0)

    def test_te_thickness(self):
        af = CSTAirfoil([0.2], [-0.2], te_thickness=0.004)
        _, yu, _, yl = af.evaluate(np.array([1.0]))
        assert yu[0] - yl[0] == pytest.approx(0.004)

    def test_spec_round_trip(self):
        af = CSTAirfoil([0.2, 0.25], [-0.1, -0.05], te_thickness=0.002, name="mycst")
        af2 = airfoil_from_spec(af.to_spec())
        assert np.allclose(np.array(af.evaluate(X)), np.array(af2.evaluate(X)))
        assert af2.designation == "mycst"


class TestSpecs:
    def test_naca_code(self):
        af = airfoil_from_spec("2412")
        assert isinstance(af, NACAAirfoil) and af.to_spec() == "2412"

    def test_naca_params(self):
        af = NACAAirfoil.from_params(0.02, 0.4, 0.12)
        af2 = airfoil_from_spec(af.to_spec())
        assert np.allclose(np.array(af.evaluate(X)), np.array(af2.evaluate(X)))

    def test_file_spec(self, tmp_path):
        x, y = _naca_selig("0012")
        path = tmp_path / "a.dat"
        path.write_text("\n".join(f"{a} {b}" for a, b in zip(x, y)))
        assert isinstance(airfoil_from_spec({"type": "file", "path": str(path)}),
                          CoordinateAirfoil)
        assert isinstance(airfoil_from_spec(str(path)), CoordinateAirfoil)

    @pytest.mark.parametrize("bad", ["24120", {"type": "nope"}, 3.0])
    def test_bad_specs(self, bad):
        with pytest.raises((ValueError, TypeError)):
            airfoil_from_spec(bad)

    def test_blend_endpoints(self):
        a, b = NACAAirfoil("0012"), CSTAirfoil([0.1], [-0.1])
        assert np.allclose(np.array(BlendedAirfoil(a, b, 0.0).evaluate(X)),
                           np.array(a.evaluate(X)))
        assert np.allclose(np.array(BlendedAirfoil(a, b, 1.0).evaluate(X)),
                           np.array(b.evaluate(X)))


# ---------------------------------------------------------------------------
# Wing integration
# ---------------------------------------------------------------------------

SPAN = 10.0
BASE = dict(
    span=SPAN, n_ribs=5, spar_positions=[0.25, 0.6], stringer_positions=[0.4],
    chord_distribution=([0, SPAN], [3.0, 1.5]),
    offset_distribution=([0, SPAN], [0.0, 1.0]),
    twist_distribution=([0, SPAN], [0.0, 0.0]),
    elevation_distribution=([0, SPAN], [0.0, 0.5]),
    n_skin_points=30, point_spacing="cosine",
)


def test_wing_with_cst_airfoil_round_trip(tmp_path):
    cst = {"type": "cst", "upper": [0.17, 0.2, 0.18], "lower": [-0.12, -0.08, -0.05]}
    w = Wing(airfoil=cst, **BASE)
    w2 = Wing.from_dict(w.to_dict())
    assert np.allclose(w.ribs[2].profile, w2.ribs[2].profile)
    save_ses(w, str(tmp_path / "cst.ses"))
    build_fe_model(w, FEAProperties()).validate()


def test_mixed_distribution_blends_between_stations():
    coords = CoordinateAirfoil(*_naca_selig("0012"))
    w = Wing(airfoil_distribution={0.0: "4415", SPAN: coords}, **BASE)
    root, mid, tip = w.airfoil_at(0.0), w.airfoil_at(SPAN / 2), w.airfoil_at(SPAN)
    assert isinstance(root, NACAAirfoil) and tip is coords
    assert isinstance(mid, BlendedAirfoil) and mid.t == pytest.approx(0.5)
    w2 = Wing.from_dict(w.to_dict())
    assert np.allclose(w.ribs[2].profile, w2.ribs[2].profile)


def test_naca_only_distribution_keeps_parameter_interpolation():
    w = Wing(airfoil_distribution={0.0: "6415", SPAN: "2409"}, **BASE)
    mid = w.airfoil_at(SPAN / 2)
    assert isinstance(mid, NACAAirfoil)
    assert mid.thickness == pytest.approx(0.12)


def test_distribution_must_cover_span():
    with pytest.raises(ValueError, match="cover"):
        WingConfig(airfoil_distribution={0.0: "2412", SPAN / 2: "0012"}, **BASE)
