"""Tests for the single section-topology source (Rib.section_loops) and its
consumers (SES writer, geometry.extract_sections)."""
from __future__ import annotations

import re

import numpy as np
import pytest

from perfilador import Wing, extract_sections, save_ses

DEMOS = ["wing_const", "wing_hollow", "wing_cuts", "wing_cuts_hollow", "wing_cuts_hollow_var_fine"]


@pytest.fixture(scope="module", params=DEMOS)
def wing(request) -> Wing:
    return Wing.from_demos(request.param)


def _flat(loops: dict) -> list[list[int]]:
    return [loop for ls in loops.values() for loop in ls]


def test_standard_loops_one_per_section(wing):
    for rib in wing.ribs:
        loops = rib.section_loops(cuts=False)
        assert list(loops) == rib.section_names()
        assert all(len(ls) == 1 for ls in loops.values())


def test_standard_loops_cover_every_profile_point(wing):
    for rib in wing.ribs:
        n = len(rib.unique_profile()[0])
        covered = set().union(*map(set, _flat(rib.section_loops(cuts=False))))
        assert covered == set(range(n))


def test_cut_loops_partition_their_section(wing):
    """Sub-sections of a cut section cover exactly the parent loop's points."""
    for rib in wing.ribs:
        if rib.cut_sections is None:
            continue
        base = rib.section_loops(cuts=False)
        for name, subs in rib.section_loops().items():
            assert set().union(*map(set, subs)) == set(base[name][0])


def test_inner_profiles_aligned_with_loops(wing):
    for rib in wing.ribs:
        for cuts in (False, True):
            assert len(rib.section_inner_profiles(cuts)) == len(_flat(rib.section_loops(cuts)))


def test_extract_sections_matches_loops(wing):
    rib = wing.ribs[0]
    px, py = rib.unique_profile()
    for poly, loop in zip(extract_sections(rib), _flat(rib.section_loops(cuts=False))):
        assert np.allclose(poly[0], poly[-1])
        assert np.allclose(poly[:-1], np.column_stack([px[loop], py[loop]]))


def test_ses_one_trimmed_surface_per_loop(wing, tmp_path):
    out = tmp_path / "w.ses"
    save_ses(wing, str(out))
    n_surf = len(re.findall(r"sgm_create_surface_trimmed_v1", out.read_text()))
    assert n_surf == sum(len(_flat(r.section_loops())) for r in wing.ribs)
