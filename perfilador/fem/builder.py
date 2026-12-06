"""Build a neutral :class:`FEModel` from a :class:`~perfilador.wing.Wing`.

Mesh layout (unchanged from the original BDF exporter):

* outer profile nodes of every rib keep the SES point IDs (``IDScheme``);
* each rib-face loop (:meth:`Rib.section_loops`: the LE/Box/TE sections,
  or their inner-cut sub-sections — same faces as the SES trimmed surfaces)
  gets a concentric CQUAD4 mesh of ``n_rib_layers`` rings towards its cavity
  contour, or towards a small virtual contour (``_SOLID_INNER_SCALE``) when
  the face is solid.  Adjacent faces share the outer nodes of the spar /
  cut edge, so the rib mesh is conforming;
* between consecutive ribs, ``n_span_div`` interpolated rows of profile
  nodes carry the skin CQUAD4s, spar-web CQUAD4s and stringer CBARs.

All entities are created with provisional handles and numbered at the end
with :class:`~perfilador.fem.ids.IDAllocator`, so ID ranges cannot collide.

Coordinate convention (consistent with the SES exporter):
    X1 = chordwise (LE → TE), X2 = thickness, X3 = spanwise (root → tip)
"""
from __future__ import annotations

import warnings

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from ..fea_props import FEAProperties
from .ids import IDAllocator
from .model import BarProperty, Element, FEModel, Material, Node, ShellProperty
from .resample import _anchor_resample

if TYPE_CHECKING:
    from ..rib import Rib
    from ..wing import Wing

# Property / material IDs (separate Nastran namespaces from GRID / elements)
MID_RIB, MID_SPAR, MID_SKIN, MID_STR = 1, 2, 3, 4
PID_RIB, PID_SPAR, PID_SKIN, PID_STR = 1, 2, 3, 4

#: First element ID is ``ELEMENT_ID_MINIMUM + 1``.
ELEMENT_ID_MINIMUM = 10_000

#: Virtual inner contour scale for solid rib faces (no cavity).
_SOLID_INNER_SCALE = 0.05

#: Order in which node / element groups are numbered.
NODE_GROUPS = ("rib_inner", "span_interp")
ELEMENT_GROUPS = ("rib", "spar", "skin", "stringer")


# ---------------------------------------------------------------------------
# Draft model with provisional handles
# ---------------------------------------------------------------------------

@dataclass
class _DraftNode:
    xyz: np.ndarray
    group: str
    tags: dict[str, Any]
    fixed_id: int | None = None


@dataclass
class _DraftElement:
    type: str
    pid: int
    nodes: tuple[int, ...]          # node handles
    group: str
    tags: dict[str, Any]
    orientation: tuple[float, float, float] | None = None


@dataclass
class _Draft:
    nodes: list[_DraftNode] = field(default_factory=list)
    elements: list[_DraftElement] = field(default_factory=list)

    def node(self, xyz, group: str, fixed_id: int | None = None, **tags) -> int:
        self.nodes.append(_DraftNode(np.asarray(xyz, dtype=float), group, tags, fixed_id))
        return len(self.nodes) - 1

    def element(self, type_: str, pid: int, nodes, group: str,
                orientation=None, **tags) -> None:
        self.elements.append(
            _DraftElement(type_, pid, tuple(nodes), group, tags, orientation)
        )

    def finalize(self) -> FEModel:
        model = FEModel()
        node_id: dict[int, int] = {}

        fixed = [(h, n) for h, n in enumerate(self.nodes) if n.fixed_id is not None]
        for h, n in fixed:
            node_id[h] = n.fixed_id
        alloc = IDAllocator(reserved_max=max((n.fixed_id for _, n in fixed), default=0))
        for group in NODE_GROUPS:
            handles = [h for h, n in enumerate(self.nodes)
                       if n.fixed_id is None and n.group == group]
            for h, nid in zip(handles, alloc.block(len(handles))):
                node_id[h] = nid
        if len(node_id) != len(self.nodes):
            raise RuntimeError("Some FE nodes belong to no numbering group")
        if len(set(node_id.values())) != len(node_id):
            raise RuntimeError("Duplicate node IDs generated")

        for h, n in enumerate(self.nodes):
            nid = node_id[h]
            model.nodes[nid] = Node(nid, n.xyz, dict(n.tags))

        ealloc = IDAllocator(minimum=ELEMENT_ID_MINIMUM)
        for group in ELEMENT_GROUPS:
            elems = [e for e in self.elements if e.group == group]
            for e, eid in zip(elems, ealloc.block(len(elems))):
                model.elements[eid] = Element(
                    eid, e.type, e.pid,
                    tuple(node_id[h] for h in e.nodes),
                    {"component": group, **e.tags},
                    e.orientation,
                )
        if len(model.elements) != len(self.elements):
            raise RuntimeError("Some FE elements belong to no numbering group")
        return model


# ---------------------------------------------------------------------------
# Mesh generation
# ---------------------------------------------------------------------------

def _solid_inner_contour(outer_coords: np.ndarray) -> np.ndarray:
    """Small virtual contour around the centroid with the loop's winding."""
    n = len(outer_coords)
    centroid = outer_coords.mean(axis=0)
    r = _SOLID_INNER_SCALE * float(np.linalg.norm(outer_coords - centroid, axis=1).max())
    start_angle = float(np.arctan2(outer_coords[0, 1] - centroid[1],
                                   outer_coords[0, 0] - centroid[0]))
    oc = np.vstack([outer_coords, outer_coords[:1]])
    signed_area = 0.5 * float(np.sum(oc[:-1, 0] * oc[1:, 1] - oc[1:, 0] * oc[:-1, 1]))
    direction = 1.0 if signed_area >= 0.0 else -1.0
    angles = start_angle + direction * np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return centroid + r * np.column_stack([np.cos(angles), np.sin(angles)])


def _skin_segment_sections(rib: Rib) -> dict[tuple[int, int], str]:
    """Map each skin segment ``(j, j+1)`` of the profile to its section name."""
    out: dict[tuple[int, int], str] = {}
    n = len(rib.unique_profile()[0])
    for name, loops in rib.section_loops(cuts=False).items():
        loop = loops[0]
        for a, b in zip(loop, loop[1:] + loop[:1]):
            if b == (a + 1) % n:
                out.setdefault((a, b), name)
    return out


def stringer_sections(rib: Rib) -> list[str | None]:
    """Section (LE / Box… / TE) of each stringer of *rib*, in
    ``rib.stringer_ids`` order: the section of the skin segment that starts
    at the stringer node."""
    seg = _skin_segment_sections(rib)
    n = len(rib.unique_profile()[0])
    out = []
    for sid in rib.stringer_ids:
        j = sid - rib.ids.point_start
        out.append(seg.get((j, (j + 1) % n)) or seg.get(((j - 1) % n, j)))
    return out


def _add_rib(draft: _Draft, rib: Rib, i: int, outer: list[int],
             n_layers: int, cuts: bool) -> None:
    """Concentric CQUAD4 rings for every face loop of rib *i*."""
    px, py = rib.unique_profile()
    z = rib.span_position
    inner_profiles = rib.section_inner_profiles(cuts=cuts)
    k_loop = 0
    for section, loops in rib.section_loops(cuts=cuts).items():
        for sub, loop in enumerate(loops):
            outer_coords = np.column_stack([px[loop], py[loop]])
            inner = inner_profiles[k_loop]
            k_loop += 1
            if inner is not None:
                inner_coords = _anchor_resample(np.column_stack(inner), outer_coords)
            else:
                inner_coords = _solid_inner_contour(outer_coords)

            n = len(loop)
            rings = [[outer[j] for j in loop]]
            for layer in range(1, n_layers + 1):
                t = layer / n_layers
                rc = (1.0 - t) * outer_coords + t * inner_coords
                rings.append([
                    draft.node([rc[j, 0], rc[j, 1], z], "rib_inner",
                               component="rib", rib=i, section=section, sub=sub)
                    for j in range(n)
                ])
            for k in range(n_layers):
                r0, r1 = rings[k], rings[k + 1]
                for j in range(n):
                    j1 = (j + 1) % n
                    draft.element("CQUAD4", PID_RIB, [r0[j], r0[j1], r1[j1], r1[j]],
                                  "rib", rib=i, y=z, section=section, sub=sub, layer=k)


def _add_bay(draft: _Draft, r: Rib, r1: Rib, bay: int,
             outer0: list[int], outer1: list[int], n_div: int) -> None:
    """Skin, spar-web and stringer elements between ribs *bay* and *bay+1*."""
    px0, py0 = r.unique_profile()
    px1, py1 = r1.unique_profile()
    z0, z1 = r.span_position, r1.span_position
    y_mid = 0.5 * (z0 + z1)  # bay-level spanwise tag (same in the SES)

    rows = [outer0]
    for k in range(1, n_div):
        t = k / n_div
        rows.append([
            draft.node([(1 - t) * px0[j] + t * px1[j],
                        (1 - t) * py0[j] + t * py1[j],
                        (1 - t) * z0 + t * z1],
                       "span_interp", component="span_interp", bay=bay, span_div=k)
            for j in range(len(px0))
        ])
    rows.append(outer1)

    def _local(rib: Rib, ids: list[int]) -> list[int]:
        return [sid - rib.ids.point_start for sid in ids]

    # Spar / stringer positions are snapped per rib: rows up to the last
    # interpolated one follow rib r, the closing row follows rib r1.
    spar_rows = [_local(r, r.spar_ids)] * (len(rows) - 1) + [_local(r1, r1.spar_ids)]
    str_rows = [_local(r, r.stringer_ids)] * (len(rows) - 1) + [_local(r1, r1.stringer_ids)]
    ns = len(r.spar_positions)
    n_upper = r.n_skin_points - 1
    seg_section = _skin_segment_sections(r)
    str_section = stringer_sections(r)
    n_unique = len(px0)

    for d, (row_a, row_b) in enumerate(zip(rows, rows[1:])):
        sa, sb = spar_rows[d], spar_rows[d + 1]
        # Spar webs: upper spar node k ↔ lower spar node (2ns-1-k)
        for k in range(ns):
            lo = 2 * ns - 1 - k
            draft.element("CQUAD4", PID_SPAR,
                          [row_a[sa[k]], row_b[sb[k]], row_b[sb[lo]], row_a[sa[lo]]],
                          "spar", bay=bay, y=y_mid, spar=k, span_div=d)
        # Skin panels around the whole profile
        for j in range(n_unique):
            j1 = (j + 1) % n_unique
            draft.element("CQUAD4", PID_SKIN,
                          [row_a[j], row_a[j1], row_b[j1], row_b[j]],
                          "skin", bay=bay, y=y_mid, span_div=d, segment=j,
                          surface="upper" if j < n_upper else "lower",
                          section=seg_section.get((j, j1)))
        # Stringers
        for k, (ja, jb) in enumerate(zip(str_rows[d], str_rows[d + 1])):
            draft.element("CBAR", PID_STR, [row_a[ja], row_b[jb]], "stringer",
                          orientation=(1.0, 0.0, 0.0),
                          bay=bay, y=y_mid, stringer=k,
                          section=str_section[k], span_div=d)


def build_fe_model(
    wing: Wing,
    fea: FEAProperties | None = None,
    n_rib_layers: int = 2,
    n_span_div: int = 1,
) -> FEModel:
    """Build the structural FE model of *wing*.

    Parameters
    ----------
    wing : Wing
    fea : FEAProperties or None
        Materials and section properties; defaults to ``wing.fea_properties``.
    n_rib_layers : int
        Concentric CQUAD4 rings per rib face (>= 1).
    n_span_div : int
        Spanwise element divisions per rib bay (>= 1).

    Raises
    ------
    ValueError
        If no :class:`FEAProperties` are available or the mesh parameters are
        invalid.
    """
    if fea is None:
        fea = wing.fea_properties
    if fea is None:
        raise ValueError(
            "FEAProperties are required to build the FE model.  "
            "Pass fea= or set fea_properties in the WingConfig."
        )
    if n_rib_layers < 1 or n_span_div < 1:
        raise ValueError("n_rib_layers and n_span_div must be >= 1")

    draft = _Draft()

    # Outer profile nodes keep the SES/IDScheme point IDs
    outer: list[list[int]] = []
    for i, rib in enumerate(wing.ribs):
        px, py = rib.unique_profile()
        ps = rib.ids.point_start
        outer.append([
            draft.node([px[j], py[j], rib.span_position], "rib_outer", fixed_id=ps + j,
                       component="rib_outer", rib=i)
            for j in range(len(px))
        ])

    for i, rib in enumerate(wing.ribs):
        _add_rib(draft, rib, i, outer[i], n_rib_layers, cuts=True)

    for bay, (r, r1) in enumerate(zip(wing.ribs, wing.ribs[1:])):
        _add_bay(draft, r, r1, bay, outer[bay], outer[bay + 1], n_span_div)

    model = draft.finalize()

    for mid, name, m in [(MID_RIB, "rib", fea.rib), (MID_SPAR, "spar", fea.spar),
                         (MID_SKIN, "skin", fea.skin), (MID_STR, "stringer", fea.stringer)]:
        model.materials[mid] = Material(mid, m.E, m.nu, m.rho, None, name)
    model.properties[PID_RIB] = ShellProperty(PID_RIB, MID_RIB, fea.rib.t, "rib")
    model.properties[PID_SPAR] = ShellProperty(PID_SPAR, MID_SPAR, fea.spar.t, "spar")
    model.properties[PID_SKIN] = ShellProperty(PID_SKIN, MID_SKIN, fea.skin.t, "skin")
    b = fea.stringer_bar
    model.properties[PID_STR] = BarProperty(PID_STR, MID_STR, b.A, b.I1, b.I2, b.J, "stringer")

    _apply_zones(model, fea)

    model.validate()
    return model


ZONE_ID_START = 101
_BASE_IDS = {"rib": (MID_RIB, PID_RIB), "spar": (MID_SPAR, PID_SPAR),
             "skin": (MID_SKIN, PID_SKIN), "stringer": (MID_STR, PID_STR)}


def _apply_zones(model: FEModel, fea: FEAProperties) -> None:
    """Give every property zone its own PID (and MID if the material is
    overridden), reassign the matching elements and tag them with ``zone``.

    Zone *k* (0-based) uses ID ``ZONE_ID_START + k`` for both PID and MID.
    """
    for k, zone in enumerate(fea.zones):
        zid = ZONE_ID_START + k
        base_mid, base_pid = _BASE_IDS[zone.component]
        o = zone.overrides()
        mid = base_mid
        if zone.overrides_material:
            m = model.materials[base_mid]
            model.materials[zid] = Material(
                zid, o.get("E", m.E), o.get("nu", m.nu), o.get("rho", m.rho), None, zone.name)
            mid = zid
        p = model.properties[base_pid]
        if isinstance(p, BarProperty):
            model.properties[zid] = BarProperty(
                zid, mid, o.get("A", p.A), o.get("I1", p.I1), o.get("I2", p.I2),
                o.get("J", p.J), zone.name)
        else:
            model.properties[zid] = ShellProperty(zid, mid, o.get("t", p.t), zone.name)

        hits = [e for e in model.elements.values() if zone.matches(e.tags)]
        if not hits:
            warnings.warn(f"Property zone {zone.name!r} matches no element", stacklevel=3)
        for e in hits:
            e.pid = zid
            e.tags["zone"] = zone.name
