"""Tests for the SOL 101 analysis layer (deck generation; solver run optional)."""
from __future__ import annotations

import numpy as np
import pytest

from perfilador import FEAProperties, Wing, build_fe_model
from perfilador.analysis import (
    G0,
    LoadCase,
    SpanwiseLift,
    StaticAnalysis,
    find_solver,
    lift_nodal_forces,
    load_set_ids,
    read_static_results,
    root_nodes,
    run_solver,
    sol101_lines,
    structural_mass,
    write_sol101,
)

SPAN = 10.0
BASE = dict(
    span=SPAN, n_ribs=4, spar_positions=[0.2, 0.65], stringer_positions=[0.35, 0.5],
    chord_distribution=([0, SPAN], [2.0, 1.0]),
    offset_distribution=([0, SPAN], [0.0, 0.5]),
    twist_distribution=([0, SPAN], [0.0, 0.0]),
    elevation_distribution=([0, SPAN], [0.0, 0.3]),
    airfoil="2412", n_skin_points=16, point_spacing="cosine",
)
LIFT = 50_000.0


@pytest.fixture(scope="module")
def setup():
    wing = Wing(fea_properties=FEAProperties(), **BASE)
    model = build_fe_model(wing, n_span_div=2)
    analysis = StaticAnalysis([
        LoadCase("lift+g", lift=SpanwiseLift(LIFT), load_factor=1.5),
        LoadCase("gravity only", load_factor=1.0),
        LoadCase("triangular lift", lift=SpanwiseLift(LIFT, chordwise="triangular"),
                 load_factor=0.0),
    ])
    return wing, model, analysis


# ---------------------------------------------------------------------------
# Loads
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chordwise", ["uniform", "triangular"])
@pytest.mark.parametrize("dist", ["elliptic", "uniform", ([0, SPAN], [1.0, 0.2])])
def test_lift_resultant(setup, dist, chordwise):
    wing, model, _ = setup
    lift = SpanwiseLift(LIFT, distribution=dist, upper_fraction=0.6, chordwise=chordwise)
    forces = lift_nodal_forces(model, wing, lift)
    total = sum(forces.values())
    assert total == pytest.approx([0.0, LIFT, 0.0], abs=1e-6 * LIFT)


def test_lift_split_between_surfaces(setup):
    wing, model, _ = setup
    lift = SpanwiseLift(LIFT, upper_fraction=1.0)
    forces = lift_nodal_forces(model, wing, lift)
    upper_nodes = {n for e in model.select(component="skin", surface="upper") for n in e.nodes}
    assert set(forces) <= upper_nodes


def test_elliptic_root_moment(setup):
    """Moment of the nodal forces ≈ elliptic L·4b/(3π)."""
    wing, model, _ = setup
    forces = lift_nodal_forces(model, wing, SpanwiseLift(LIFT))
    m = sum(f[1] * model.nodes[n].xyz[2] for n, f in forces.items())
    assert m == pytest.approx(LIFT * 4 * SPAN / (3 * np.pi), rel=0.03)


def test_triangular_moves_centre_of_pressure_forward(setup):
    wing, model, _ = setup

    def cp(chordwise):
        forces = lift_nodal_forces(model, wing, SpanwiseLift(LIFT, chordwise=chordwise))
        # relative to the local LE: x minus the strip's minimum x
        xs = {n: model.nodes[n].xyz[0] - float(wing.offset_at(model.nodes[n].xyz[2]))
              for n in forces}
        chord = {n: float(wing.chord_at(model.nodes[n].xyz[2])) for n in forces}
        return sum(f[1] * xs[n] / chord[n] for n, f in forces.items()) / LIFT

    assert cp("triangular") < cp("uniform") - 0.1
    assert cp("triangular") == pytest.approx(1 / 3, abs=0.06)


def test_root_nodes_are_the_root_rib(setup):
    _, model, _ = setup
    roots = root_nodes(model)
    assert roots and all(abs(model.nodes[n].xyz[2]) < 1e-9 for n in roots)
    rib0 = {n for e in model.select(component="rib", rib=0) for n in e.nodes}
    assert rib0 <= set(roots)


def test_structural_mass_positive(setup):
    assert structural_mass(setup[1]) > 0


@pytest.mark.parametrize("bad", ["parabolic"])
def test_bad_distribution(setup, bad):
    wing, model, _ = setup
    with pytest.raises(ValueError):
        lift_nodal_forces(model, wing, SpanwiseLift(LIFT, distribution=bad))
    with pytest.raises(ValueError):
        lift_nodal_forces(model, wing, SpanwiseLift(LIFT, chordwise=bad))


# ---------------------------------------------------------------------------
# Deck
# ---------------------------------------------------------------------------

def test_case_control(setup):
    wing, model, analysis = setup
    lines = sol101_lines(model, wing, analysis)
    i_bulk = lines.index("BEGIN BULK")
    cc = lines[:i_bulk]
    assert cc[1:3] == ["SOL 101", "CEND"]
    assert "SPC = 1" in cc
    for k in (1, 2, 3):
        assert f"SUBCASE {k}" in cc and f"  LOAD = {load_set_ids(k)[0]}" in cc
    assert lines[-1] == "ENDDATA"


def test_deck_reads_in_pynastran(setup, tmp_path):
    pytest.importorskip("pyNastran")
    from pyNastran.bdf.bdf import BDF

    wing, model, analysis = setup
    path = tmp_path / "deck.bdf"
    write_sol101(model, wing, analysis, str(path))
    bdf = BDF(debug=None)
    bdf.read_bdf(str(path), xref=True)
    assert bdf.sol == 101
    assert len(bdf.subcases) - 1 == 3  # + global subcase 0
    assert bdf.params["POST"].values[0] == -1
    spc_nodes = {n for c in bdf.spcs[1] for n in c.node_ids}
    assert spc_nodes == set(root_nodes(model))
    # Lift FORCE set of case 1 sums to the requested lift
    sid_f = load_set_ids(1)[1]
    total = sum(np.asarray(f.xyz) * f.mag for f in bdf.loads[sid_f])
    assert total == pytest.approx([0.0, LIFT, 0.0], abs=1e-3 * LIFT)
    # GRAV of case 1: n·g downwards
    grav = bdf.loads[load_set_ids(1)[2]][0]
    assert grav.scale * np.asarray(grav.N) == pytest.approx([0.0, -1.5 * G0, 0.0])
    # Gravity-only and lift-only cases combine just one set
    assert len(bdf.load_combinations[load_set_ids(2)[0]][0].load_ids) == 1
    assert len(bdf.load_combinations[load_set_ids(3)[0]][0].load_ids) == 1


def test_case_without_load_rejected(setup, tmp_path):
    wing, model, _ = setup
    with pytest.raises(ValueError, match="no load"):
        sol101_lines(model, wing, StaticAnalysis([LoadCase("empty", load_factor=0.0)]))


# ---------------------------------------------------------------------------
# End-to-end with MYSTRAN (skipped when not installed)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(find_solver("mystran") is None, reason="MYSTRAN not available")
def test_mystran_equilibrium(setup, tmp_path):
    pytest.importorskip("pyNastran")
    wing, model, analysis = setup
    deck = tmp_path / "wing.bdf"
    write_sol101(model, wing, analysis, str(deck))
    results = read_static_results(run_solver(deck, "mystran"))
    mass = structural_mass(model)
    expected = [LIFT - 1.5 * G0 * mass, -G0 * mass, LIFT]
    for k, exp in enumerate(expected, start=1):
        r = results[k]
        assert -r.reaction_total()[1] == pytest.approx(exp, rel=1e-4)
    tip = max(n.xyz[2] for n in model.nodes.values())
    tip_uy = [r.displacements[n][1] for n, nd in model.nodes.items()
              if abs(nd.xyz[2] - tip) < 1e-9 for r in [results[3]]]
    assert np.mean(tip_uy) > 0  # lift bends the wing upwards
