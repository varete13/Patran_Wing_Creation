"""Tests for property zones (sub-groups with overridden properties)."""
from __future__ import annotations

import re
from collections import defaultdict

import pytest

from perfilador import FEAProperties, Wing, build_fe_model, save_ses
from perfilador.exporters.bdf import write_bdf
from perfilador.exporters.ses import zone_entities
from perfilador.fem.builder import PID_SKIN, ZONE_ID_START
from perfilador.zones import PropertyZone, match_value

SPAN = 12.0
BASE = dict(
    span=SPAN, n_ribs=5,
    spar_positions=[0.2, 0.65], stringer_positions=[0.35, 0.5],
    chord_distribution=([0, SPAN], [4.0, 1.5]),
    offset_distribution=([0, SPAN], [0.0, 2.0]),
    twist_distribution=([0, SPAN], [0.0, -0.03]),
    elevation_distribution=([0, SPAN], [0.0, 0.6]),
    airfoil="2412", n_skin_points=20, point_spacing="cosine",
)

ZONES = [
    {"name": "skin_root", "component": "skin", "where": {"bay": {"max": 1}}, "t": 0.005},
    {"name": "skin_root_box_top", "component": "skin",
     "where": {"bay": 0, "section": "Box", "surface": "upper"}, "t": 0.007, "E": 72e9},
    {"name": "box_ribs", "component": "rib", "where": {"section": "Box"}, "t": 0.004},
    {"name": "spar_front", "component": "spar", "where": {"spar": 0}, "t": 0.006},
    {"name": "str_root", "component": "stringer", "where": {"bay": [0, 1]}, "A": 2e-4},
]


def _wing(zones=ZONES, **kw) -> Wing:
    return Wing(fea_properties=FEAProperties(zones=zones), **{**BASE, **kw})


# ---------------------------------------------------------------------------
# Selectors and validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value, criterion, expected", [
    (2, 2, True), (2, 3, False),
    (2, [1, 2], True), (5, [1, 2], False),
    (2, {"min": 2}, True), (1, {"min": 2}, False), (3, {"max": 3}, True),
    (None, {"min": 0}, False),
    ("Box", "Box", True), ("Box", ["LE", "TE"], False),
    (4, lambda v: v % 2 == 0, True),
])
def test_match_value(value, criterion, expected):
    assert match_value(value, criterion) is expected


@pytest.mark.parametrize("kwargs, msg", [
    (dict(name="z", component="wing", t=1e-3), "component"),
    (dict(name="z", component="skin", where={"layer": 0}, t=1e-3), "not allowed"),
    (dict(name="z", component="skin", where={"span_div": 0}, t=1e-3), "not allowed"),
    (dict(name="z", component="skin", A=1e-4), "cannot be set"),
    (dict(name="z", component="stringer", t=1e-3), "cannot be set"),
    (dict(name="z", component="skin"), "does not override"),
    (dict(name="z", component="skin", t=-1.0), "> 0"),
    (dict(name="z", component="skin", where={"bay": {"from": 1}}, t=1e-3), "min"),
    (dict(name="", component="skin", t=1e-3), "name"),
])
def test_zone_validation(kwargs, msg):
    with pytest.raises(ValueError, match=msg):
        PropertyZone(**kwargs)


def test_duplicate_names_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        FEAProperties(zones=[ZONES[0], ZONES[0]])


def test_select_with_rich_criteria():
    model = build_fe_model(Wing(**BASE), FEAProperties())
    root = model.select(component="skin", bay={"max": 1})
    assert root and {e.tags["bay"] for e in root} == {0, 1}
    some = model.select(component="rib", section=["LE", "TE"])
    assert {e.tags["section"] for e in some} == {"LE", "TE"}


# ---------------------------------------------------------------------------
# FE model / BDF
# ---------------------------------------------------------------------------

class TestFEModelZones:
    def setup_method(self):
        self.wing = _wing()
        self.model = build_fe_model(self.wing)

    def test_each_zone_gets_its_property(self):
        for k, z in enumerate(ZONES):
            pid = ZONE_ID_START + k
            assert self.model.properties[pid].name == z["name"]
            elems = self.model.select(zone=z["name"])
            assert elems and all(e.pid == pid for e in elems)

    def test_last_zone_wins(self):
        p_general = ZONE_ID_START + 0
        p_specific = ZONE_ID_START + 1
        top_box_root = self.model.select(component="skin", bay=0, section="Box",
                                         surface="upper")
        assert top_box_root and all(e.pid == p_specific for e in top_box_root)
        others_root = [e for e in self.model.select(component="skin", bay={"max": 1})
                       if e not in top_box_root]
        assert others_root and all(e.pid == p_general for e in others_root)
        assert all(e.pid == PID_SKIN for e in self.model.select(component="skin", bay={"min": 2}))

    def test_overridden_values_and_inheritance(self):
        fea = self.wing.fea_properties
        p = self.model.properties[ZONE_ID_START + 1]
        assert p.t == 0.007 and p.mid == ZONE_ID_START + 1
        m = self.model.materials[p.mid]
        assert m.E == 72e9 and m.rho == fea.skin.rho and m.nu == fea.skin.nu
        # Zones without material overrides reuse the base material
        assert self.model.properties[ZONE_ID_START + 0].mid == 3
        bar = self.model.properties[ZONE_ID_START + 4]
        assert bar.A == 2e-4 and bar.I1 == fea.stringer_bar.I1

    def test_unmatched_zone_warns(self):
        with pytest.warns(UserWarning, match="matches no element"):
            build_fe_model(_wing([{"name": "nothing", "component": "skin",
                                   "where": {"bay": 99}, "t": 1e-3}]))

    def test_bdf_cards(self, tmp_path):
        path = tmp_path / "zones.bdf"
        write_bdf(self.model, str(path))
        pytest.importorskip("pyNastran")
        from pyNastran.bdf.bdf import BDF

        bdf = BDF(debug=None)
        bdf.read_bdf(str(path), xref=True)
        for k in range(len(ZONES)):
            assert ZONE_ID_START + k in bdf.properties
        assert bdf.properties[ZONE_ID_START + 1].t == pytest.approx(0.007)
        assert bdf.materials[ZONE_ID_START + 1].e == pytest.approx(72e9)


def test_round_trip_json():
    w = _wing()
    w2 = Wing.from_dict(w.to_dict())
    assert [z.to_dict() for z in w2.fea_properties.zones] == \
        [PropertyZone(**z).to_dict() for z in ZONES]
    assert "zones" not in FEAProperties().to_dict()


# ---------------------------------------------------------------------------
# SES groups
# ---------------------------------------------------------------------------

def _ses_groups(path) -> dict[str, list[str]]:
    groups = defaultdict(list)
    for m in re.finditer(r'ga_group_entity_add\(\s*"(Zona_[^"]+)",\s*"([^"]+)"', path.read_text()):
        groups[m.group(1)].append(m.group(2))
    return groups


def test_ses_zone_groups(tmp_path):
    w = _wing()
    path = tmp_path / "zones.ses"
    save_ses(w, str(path))
    text = path.read_text()
    groups = _ses_groups(path)
    for z in ZONES:
        assert f'ga_group_create( "Zona_{z["name"]}" )' in text
        assert groups[f"Zona_{z['name']}"], z["name"]
    # Every zone entity really exists in the SES file
    for ents in groups.values():
        for ent in ents:
            kind, sid = ent.split()
            assert re.search(rf'"{sid}"', text), ent
    # Entities belong to one zone only (last wins)
    all_ents = [e for ents in groups.values() for e in ents]
    assert len(all_ents) == len(set(all_ents))


def test_ses_bdf_zone_parity():
    """The SES zone groups select the same structure as the BDF zones."""
    w = _wing()
    model = build_fe_model(w)
    ses_keys, fe_keys = defaultdict(set), defaultdict(set)
    from perfilador.zones import ZONE_TAGS, resolve_zone

    zones = w.fea_properties.zones
    for _, tags in zone_entities(w):
        z = resolve_zone(zones, tags)
        if z:
            keys = ZONE_TAGS[tags["component"]]
            ses_keys[z.name].add(tuple(tags.get(k) for k in sorted(keys)))
    for e in model.elements.values():
        if "zone" in e.tags:
            keys = ZONE_TAGS[e.tags["component"]]
            fe_keys[e.tags["zone"]].add(tuple(e.tags.get(k) for k in sorted(keys)))
    assert ses_keys == fe_keys


def test_no_zones_no_groups(tmp_path):
    path = tmp_path / "plain.ses"
    save_ses(Wing(**BASE), str(path))
    assert "Zona_" not in path.read_text()


def test_zones_with_inner_cuts():
    w = _wing([{"name": "le_cut", "component": "rib", "where": {"section": "LE", "sub": 1},
                "t": 0.002}], inner_cuts_xc=[(0.08, 0.12)])
    model = build_fe_model(w)
    hit = model.select(zone="le_cut")
    assert hit and {e.tags["sub"] for e in hit} == {1}


# ---------------------------------------------------------------------------
# Spanwise position selector (y)
# ---------------------------------------------------------------------------

STATIONS = [0.0, 1.0, 2.5, 5.0, 8.0, SPAN]  # bay mid-spans: 0.5, 1.75, 3.75, 6.5, 10


def _wing_y(zones):
    kw = {k: v for k, v in BASE.items() if k != "n_ribs"}
    return Wing(rib_stations=STATIONS, fea_properties=FEAProperties(zones=zones), **kw)


class TestSpanwiseSelector:
    def test_y_tags(self):
        model = build_fe_model(_wing_y([]))
        assert {e.tags["y"] for e in model.select(component="rib")} == set(STATIONS)
        mids = {0.5 * (a + b) for a, b in zip(STATIONS, STATIONS[1:])}
        for comp in ("skin", "spar", "stringer"):
            assert {e.tags["y"] for e in model.select(component=comp)} == mids

    def test_inboard_outboard_partition(self):
        zones = [
            {"name": "in", "component": "skin", "where": {"y": {"max": 4.0}}, "t": 0.006},
            {"name": "out", "component": "skin", "where": {"y": {"min": 4.0}}, "t": 0.003},
        ]
        model = build_fe_model(_wing_y(zones))
        skin = model.select(component="skin")
        assert all("zone" in e.tags for e in skin)            # no gaps
        assert {e.tags["bay"] for e in skin if e.tags["zone"] == "in"} == {0, 1, 2}
        assert {e.tags["bay"] for e in skin if e.tags["zone"] == "out"} == {3, 4}

    def test_bay_split_by_its_centre(self):
        # Boundary at 3.0 m falls inside bay 2 ([2.5, 5.0], centre 3.75) → outboard
        zones = [{"name": "in", "component": "spar", "where": {"y": {"max": 3.0}}, "t": 0.008}]
        model = build_fe_model(_wing_y(zones))
        assert {e.tags["bay"] for e in model.select(zone="in")} == {0, 1}

    def test_ribs_by_position(self):
        zones = [{"name": "root_ribs", "component": "rib", "where": {"y": {"max": 2.5}}, "t": 0.005}]
        model = build_fe_model(_wing_y(zones))
        assert {e.tags["rib"] for e in model.select(zone="root_ribs")} == {0, 1, 2}

    def test_ses_groups_follow_y(self, tmp_path):
        zones = [{"name": "tip", "component": "stringer", "where": {"y": {"min": 6.0}}, "A": 3e-4}]
        w = _wing_y(zones)
        path = tmp_path / "y.ses"
        save_ses(w, str(path))
        n_str = len(w.ribs[0].stringer_ids)  # upper + lower per position
        assert len(_ses_groups(path)["Zona_tip"]) == 2 * n_str  # bays 3 and 4

    def test_selector_on_model(self):
        model = build_fe_model(_wing_y([]))
        assert {e.tags["bay"] for e in model.select(component="skin", y={"min": 5.0})} == {3, 4}


def test_stringer_section_tag_and_zone():
    """Stringers carry the section they sit in (spars at 0.2 / 0.65)."""
    w = _wing([{"name": "box_str", "component": "stringer",
                "where": {"section": "Box"}, "A": 5e-4}])
    model = build_fe_model(w)
    bars = model.select(component="stringer")
    assert {e.tags["section"] for e in bars} == {"Box"}  # 0.35 and 0.5 are in the box
    assert all(e.tags.get("zone") == "box_str" for e in bars)

    w2 = Wing(**{**BASE, "stringer_positions": [0.1, 0.4, 0.8]})
    secs = {e.tags["stringer"]: e.tags["section"]
            for e in build_fe_model(w2, FEAProperties()).select(component="stringer")}
    assert sorted(set(secs.values())) == ["Box", "LE", "TE"]
