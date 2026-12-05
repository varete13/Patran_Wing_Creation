"""Tests for the neutral FE model layer (perfilador.fem)."""
from __future__ import annotations

import numpy as np
import pytest
from pyNastran.bdf.bdf import BDF

from perfilador import FEAProperties, FEModel, NACAAirfoil, Wing, build_fe_model, save_bdf
from perfilador.fem import next_block
from perfilador.fem.ids import IDAllocator


# ---------------------------------------------------------------------------
# ID allocation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("max_id, expected", [
    (110_048, 200_001),
    (11_040, 20_001),
    (999, 1_001),
    (200_000, 300_001),
    (0, 1),
])
def test_next_block(max_id, expected):
    assert next_block(max_id) == expected


def test_allocator_blocks_never_overlap():
    alloc = IDAllocator(reserved_max=110_048)
    a = alloc.block(50_000)
    b = alloc.block(120_000)
    c = alloc.block(10)
    assert a[0] == 200_001
    assert b[0] > a[-1] and c[0] > b[-1]


def test_allocator_minimum():
    assert IDAllocator(minimum=10_000).block(3)[0] == 10_001


# ---------------------------------------------------------------------------
# Large wing: the old fixed ranges (inner nodes at 200 001) collided with the
# outer profile IDs of rib 10 (point_start = 200 000 for 600 skin points).
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def big_wing() -> Wing:
    span = 20.0
    return Wing(
        span=span,
        n_ribs=10,
        spar_positions=[0.2, 0.65],
        stringer_positions=[0.3, 0.5],
        chord_distribution=([0, span], [6.0, 2.0]),
        offset_distribution=([0, span], [0.0, 3.0]),
        twist_distribution=([0, span], [0.0, 0.0]),
        elevation_distribution=([0, span], [0.0, 1.0]),
        airfoil=NACAAirfoil("2412"),
        n_skin_points=600,
        min_point_spacing=None,
        wall_thickness=[0.05, 0.08, 0.04],
    )


def test_big_wing_ids_unique_and_written(big_wing, tmp_path):
    out = tmp_path / "big.bdf"
    model = save_bdf(big_wing, str(out), FEAProperties(), n_rib_layers=2, n_span_div=2)
    outer_max = max(r.ids.point_start for r in big_wing.ribs) + 2 * big_wing.n_skin_points
    assert outer_max > 200_001, "fixture must reproduce the old collision"

    bdf = BDF(debug=None)
    bdf.read_bdf(str(out))  # raises on duplicate GRID / element IDs
    assert len(bdf.nodes) == len(model.nodes)
    assert len(bdf.elements) == len(model.elements)


# ---------------------------------------------------------------------------
# Tags / traceability
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model_hollow() -> tuple[Wing, FEModel]:
    wing = Wing.from_demos("wing_hollow")
    return wing, build_fe_model(wing, FEAProperties(), n_rib_layers=2, n_span_div=3)


_REQUIRED_TAGS = {
    "rib":      {"component", "rib", "section", "sub", "layer"},
    "spar":     {"component", "bay", "spar", "span_div"},
    "skin":     {"component", "bay", "span_div", "surface", "section"},
    "stringer": {"component", "bay", "stringer", "span_div"},
}


def test_every_element_fully_tagged(model_hollow):
    _, model = model_hollow
    for e in model.elements.values():
        comp = e.tags["component"]
        assert _REQUIRED_TAGS[comp] <= set(e.tags), (e.id, e.tags)


def test_skin_panels_have_a_section(model_hollow):
    _, model = model_hollow
    assert all(e.tags["section"] in ("LE", "Box", "TE")
               for e in model.select(component="skin"))


def test_select_skin_bay(model_hollow):
    wing, model = model_hollow
    n_unique = len(wing.ribs[0].unique_profile()[0])
    assert len(model.select(component="skin", bay=0)) == 3 * n_unique
    assert len(model.select(component="skin", bay=0, span_div=1)) == n_unique


def test_select_rib_section(model_hollow):
    wing, model = model_hollow
    rib = wing.ribs[2]
    n_box = len(rib.section_loops(cuts=False)["Box"][0])
    assert len(model.select(component="rib", rib=2, section="Box")) == 2 * n_box


def test_outer_nodes_keep_ses_point_ids(model_hollow):
    wing, model = model_hollow
    for i, rib in enumerate(wing.ribs):
        px, py = rib.unique_profile()
        for j in (0, len(px) // 2, len(px) - 1):
            node = model.nodes[rib.ids.point_start + j]
            assert node.tags == {"component": "rib_outer", "rib": i}
            assert np.allclose(node.xyz, [px[j], py[j], rib.span_position])


def test_model_validates(model_hollow):
    _, model = model_hollow
    model.validate()
    assert set(model.properties) == {1, 2, 3, 4}


def test_missing_fea_raises():
    wing = Wing.from_demos("wing_const")
    with pytest.raises(ValueError, match="FEAProperties"):
        build_fe_model(wing)


# ---------------------------------------------------------------------------
# Inner cuts: SES / BDF parity
# ---------------------------------------------------------------------------

_CUT_DEMOS = ["wing_cuts", "wing_cuts_hollow", "wing_cuts_hollow_var", "wing_cuts_hollow_var_fine"]


@pytest.fixture(scope="module", params=_CUT_DEMOS)
def cut_model(request) -> tuple[Wing, FEModel]:
    wing = Wing.from_demos(request.param)
    return wing, build_fe_model(wing, FEAProperties(), n_rib_layers=2, n_span_div=2)


def test_rib_faces_match_ses_surfaces(cut_model, tmp_path):
    """Every SES trimmed rib surface has its own meshed face in the FE model."""
    import re

    from perfilador import save_ses

    wing, model = cut_model
    ses = tmp_path / "w.ses"
    save_ses(wing, str(ses))
    n_ses = len(re.findall(r"sgm_create_surface_trimmed_v1", ses.read_text()))
    faces = {(e.tags["rib"], e.tags["section"], e.tags["sub"])
             for e in model.select(component="rib")}
    assert len(faces) == n_ses
    assert any(sub > 0 for _, _, sub in faces), "cuts should create sub-sections"


def test_cut_rib_mesh_has_no_degenerate_quads(cut_model):
    _, model = cut_model
    bad = [e.id for e in model.select(type="CQUAD4") if len(set(e.nodes)) < 4]
    assert bad == []


def test_cut_rib_mesh_has_no_orphan_nodes(cut_model):
    _, model = cut_model
    used = {n for e in model.elements.values() for n in e.nodes}
    assert set(model.nodes) == used


def test_cut_edge_is_shared_by_both_sub_sections(cut_model):
    """The two sub-sections of a cut share both cut-end nodes (conforming)."""
    wing, model = cut_model
    rib = wing.ribs[0]
    ps = rib.ids.point_start
    for name, subs in rib.section_loops().items():
        if len(subs) < 2:
            continue
        ends = [{ps + sub[0], ps + sub[-1]} for sub in subs]
        for k, end in enumerate(ends):
            face_nodes = {n for e in model.select(component="rib", rib=0,
                                                   section=name, sub=k)
                          for n in e.nodes}
            assert end <= face_nodes


def test_cut_bdf_readable(cut_model, tmp_path):
    from perfilador import write_bdf

    _, model = cut_model
    out = tmp_path / "cut.bdf"
    write_bdf(model, str(out))
    bdf = BDF(debug=None)
    bdf.read_bdf(str(out))
    assert len(bdf.elements) == len(model.elements)
