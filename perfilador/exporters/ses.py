"""Patran SES session-file exporter.

Generates session commands for grids, curves, trimmed surfaces, spar panels,
stringer segments and skin quad panels.
"""
from __future__ import annotations

try:
    from itertools import pairwise
except ImportError:  # Python < 3.10
    from itertools import tee

    def pairwise(iterable):
        a, b = tee(iterable)
        next(b, None)
        return zip(a, b)
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..id_manager import IDScheme
    from ..rib import Rib
    from ..wing import Wing

# Group names written into the SES file (kept in original Spanish for
# backward-compatibility with existing Patran sessions).
GROUP_RIBS = "Secciones_Ala"
GROUP_SPARS = "Tramos_Largueros"
GROUP_STRINGERS = "Tramos_Largerillos"
GROUP_SKINS = "Secciones_Piel"
# Prefix of the Patran group created for each property zone
GROUP_ZONE_PREFIX = "Zona_"


def _local_ids_to_pwl_str(local_indices: list[int], point_start: int) -> str:
    """Format a list of local profile indices as an ``asm_const_line_pwl`` point string.

    Converts local indices to Nastran IDs, groups them into consecutive ranges,
    and appends the first ID at the end to close the loop.

    Example
    -------
    local_indices=[0,1,2,8,9], point_start=101000
    → ``"Point 101000:101002 101008:101009 101000"``
    """
    nastran = [idx + point_start for idx in local_indices]
    ranges: list[str] = []
    start = prev = nastran[0]
    for nid in nastran[1:]:
        if nid == prev + 1:
            prev = nid
        else:
            ranges.append(f"{start}" if start == prev else f"{start}:{prev}")
            start = prev = nid
    ranges.append(f"{start}" if start == prev else f"{start}:{prev}")
    return "Point " + " ".join(ranges) + f" {nastran[0]}"


def _grid_cmd(gid: int, x: float, y: float, z: float) -> str:
    return (
        f'asm_const_grid_xyz("{gid:<7.0f}",'
        f'"[{x:<7.4f} {y:<7.4f} {z:<7.4f}]", '
        f'"Coord 0", asm_create_grid_xyz_created_ids) \n'
    )


def _rib_geometry_commands(
    rib: Rib,
    surface_counter: int,
    inner_stride: int | None = None,
) -> tuple[list[str], int]:
    """SES commands for one rib: grid points, PWL curves and trimmed surfaces.

    One trimmed surface is created per rib-face loop of
    :meth:`Rib.section_loops` (standard LE/Box/TE sections, or the inner-cut
    sub-sections), with an inner boundary when the loop has a cavity
    (:meth:`Rib.section_inner_profiles`).

    *inner_stride* is the number of inner grid IDs reserved per rib.  When
    given, a rib that needs more raises ``ValueError`` instead of writing
    IDs that belong to the next rib.

    Returns the command lines and the updated surface counter.
    """
    cmds: list[str] = []
    cmds.append(
        f"#Curves/Surface for rib {rib.ids.rib_index}, "
        f"at y={rib.span_position:.2f}m \n"
    )
    z = rib.span_position

    # --- Outer profile grid points (skip the closing duplicate) ---
    cmds.append("STRING asm_create_grid_xyz_created_ids[VIRTUAL]\n")
    px, py = rib.unique_profile()
    for k in range(len(px)):
        cmds.append(_grid_cmd(rib.ids.point_start + k, px[k], py[k], z))

    # --- Inner contour grid points (one consecutive ID block per loop) ---
    loops = [loop for ls in rib.section_loops().values() for loop in ls]
    inner_profiles = rib.section_inner_profiles()
    inner_ranges: list[tuple[int, int] | None] = []
    inner_id = rib.ids.inner_point_start
    for profile in inner_profiles:
        if profile is None:
            inner_ranges.append(None)
            continue
        ix, iy = profile
        first_inner_id = inner_id
        for k in range(len(ix) - 1):  # skip closing duplicate
            cmds.append(_grid_cmd(inner_id, ix[k], iy[k], z))
            inner_id += 1
        inner_ranges.append((first_inner_id, inner_id - 1))

    n_inner_used = inner_id - rib.ids.inner_point_start
    if inner_stride is not None and n_inner_used > inner_stride:
        raise ValueError(
            f"Rib {rib.ids.rib_index} (y={rib.span_position:.3f}m) needs "
            f"{n_inner_used} inner grid IDs but the ID scheme reserves "
            f"{inner_stride} per rib; they would overlap the next rib."
        )

    # --- PWL curves and trimmed surface per loop ---
    cmds.append("STRING asm_create_line_pwl_created_ids[VIRTUAL]\n")
    for loop, id_range in zip(loops, inner_ranges):
        surface_counter += 1
        n_outer_curves = len(loop)  # closed PWL: one segment per point
        cmds.append(
            f'asm_const_line_pwl( "1", '
            f'"{_local_ids_to_pwl_str(loop, rib.ids.point_start)}", '
            f"asm_create_line_pwl_created_ids )\n"
        )

        inner_curves_field = ""
        if id_range is not None:
            first_id, last_id = id_range
            n_inner_curves = last_id - first_id + 1
            inner_curve_start = n_outer_curves + 1
            inner_range_str = (
                f"{first_id}:{last_id}" if first_id != last_id else str(first_id)
            )
            cmds.append(
                f'asm_const_line_pwl( "{inner_curve_start}", '
                f'"Point {inner_range_str} {first_id}", '
                f"asm_create_line_pwl_created_ids )\n"
            )
            inner_end = n_outer_curves + n_inner_curves
            inner_curves_field = f"Curve {inner_curve_start}:{inner_end}"

        cmds.append("STRING sgm_surface_trimmed__created_id[VIRTUAL]\n")
        cmds.append(
            f'sgm_create_surface_trimmed_v1( "{surface_counter}", '
            f'"Curve 1:{n_outer_curves}", '
            f'"{inner_curves_field}", "", '
            f"TRUE, TRUE, TRUE, TRUE, sgm_surface_trimmed__created_id )\n"
        )
        cmds.append(
            f'ga_group_entity_add( "{GROUP_RIBS}", '
            f'"Surface {surface_counter}" )\n'
        )

    return cmds, surface_counter


def save_ses(wing: Wing, filename: str | None = None) -> None:
    """Write a complete Patran SES session file for *wing*."""
    if filename is None:
        filename = (
            f"Wing_{wing.span:.0f}m_{wing.n_ribs:.0f}_s_"
            f"{wing.n_skin_points}_pts_skin.ses.01"
        )

    s = wing.id_scheme

    with open(filename, "w") as f:
        # Header and group creation
        f.write(
            f"#Points for {wing.n_ribs} sections of the "
            f"{wing.span:.2f}m wing \n"
        )
        f.write(f'ga_group_create( "{GROUP_RIBS}" )\n')
        f.write(f'ga_group_create( "{GROUP_SPARS}" )\n')
        f.write(f'ga_group_create( "{GROUP_STRINGERS}" )\n')
        f.write(f'ga_group_create( "{GROUP_SKINS}" )\n')

        # --- Per-rib geometry (grids, curves, trimmed surfaces) ---
        surface_counter = 0
        for rib in wing.ribs:
            # Initialise the surface counter for this rib exactly as the
            # original: base + stride * rib_index
            surface_counter = rib.ids.surface_base
            cmds, surface_counter = _rib_geometry_commands(
                rib, surface_counter, s.inner_point_stride
            )
            for line in cmds:
                f.write(line)

        # --- Spar / stringer segments between consecutive ribs ---
        f.write("STRING asm_line_2point_created_ids[VIRTUAL]\n")
        for prev_rib, next_rib in pairwise(wing.ribs):
            ids_prev = sorted(prev_rib.stringer_ids)
            ids_next = sorted(next_rib.stringer_ids)

            for prev_pt, next_pt in zip(ids_prev, ids_next):
                id_line = prev_pt - s.point_base + s.line_base
                f.write(
                    f'asm_const_line_2point( "{id_line:.0f}", '
                    f'"Point {prev_pt}", "Point {next_pt}",'
                    f'0,"",50.,1, asm_line_2point_created_ids )\n'
                )
                f.write(
                    f'ga_group_entity_add( "{GROUP_STRINGERS}", '
                    f'"Line {id_line}" )\n'
                )


            # Spar panel surfaces between consecutive ribs
            f.write("STRING sgm_create_surface__created_ids[VIRTUAL]\n")
            for n in range(1, len(wing.spar_positions) + 1):
                id_surf = (
                    s.surface_spar_base
                    + prev_rib.ids.rib_index * s.surface_spar_stride
                    + n - 1
                )
                p1 = prev_rib.spar_ids[n - 1]
                p2 = next_rib.spar_ids[n - 1]
                p3 = next_rib.spar_ids[-n]
                p4 = prev_rib.spar_ids[-n]

                f.write(
                    f'sgm_const_surface_vertex("{id_surf:.0f}",'
                    f'"Point {p1:.0f}","Point {p2:.0f}",'
                    f'"Point {p3:.0f}","Point {p4:.0f}",'
                    f"sgm_create_surface__created_ids)\n"
                )
                f.write(
                    f'ga_group_entity_add( "{GROUP_SPARS}",'
                    f'"Surface {id_surf:.0f}")\n'
                )

        # --- Skin quad panels ---
        f.write("STRING sgm_create_surface_created_ids[VIRTUAL]\n")
        for prev_rib, next_rib in pairwise(wing.ribs):
            n_sp = prev_rib.n_skin_points
            pts_1 = [prev_rib.ids.point_start + i for i in range(2 * n_sp - 2)]
            pts_1.append(pts_1[0])
            pts_2 = [next_rib.ids.point_start + i for i in range(2 * n_sp - 2)]
            pts_2.append(pts_2[0])

            for n, ((p1, p2), (p4, p3)) in enumerate(
                pairwise(zip(pts_1, pts_2))
            ):
                surf_id = (
                    s.surface_skin_base
                    + prev_rib.ids.rib_index * s.surface_skin_stride
                    + n
                )
                f.write(
                    f'sgm_const_surface_vertex("{surf_id:.0f}",'
                    f'"Point {p1:.0f}","Point {p2:.0f}",'
                    f'"Point {p3:.0f}","Point {p4:.0f}",'
                    f"sgm_create_surface_created_ids)\n"
                )
                f.write(
                    f'ga_group_entity_add( "{GROUP_SKINS}",'
                    f'"Surface {surf_id:.0f}")\n'
                )

        # --- Property-zone sub-groups ---
        for line in _zone_group_commands(wing):
            f.write(line)


def zone_entities(wing: Wing) -> list[tuple[str, dict]]:
    """Every SES entity with the tags property zones select on.

    Returns ``(entity, tags)`` pairs such as
    ``("Surface 1011", {"component": "rib", "rib": 0, "section": "LE", "sub": 0})``.
    Tags and indices match those of :func:`perfilador.fem.build_fe_model`.
    """
    from ..fem.builder import _skin_segment_sections, stringer_sections

    s = wing.id_scheme
    out: list[tuple[str, dict]] = []
    for i, rib in enumerate(wing.ribs):
        k = 0
        for section, loops in rib.section_loops().items():
            for sub in range(len(loops)):
                k += 1
                out.append((f"Surface {rib.ids.surface_base + k}",
                            {"component": "rib", "rib": i, "y": rib.span_position,
                             "section": section, "sub": sub}))
    for bay, (r, r1) in enumerate(pairwise(wing.ribs)):
        y_mid = 0.5 * (r.span_position + r1.span_position)
        for k, (pt, sec) in enumerate(zip(r.stringer_ids, stringer_sections(r))):
            out.append((f"Line {pt - s.point_base + s.line_base}",
                        {"component": "stringer", "bay": bay, "y": y_mid, "stringer": k,
                         "section": sec}))
        for k in range(len(wing.spar_positions)):
            sid = s.surface_spar_base + r.ids.rib_index * s.surface_spar_stride + k
            out.append((f"Surface {sid}",
                        {"component": "spar", "bay": bay, "y": y_mid, "spar": k}))
        seg_section = _skin_segment_sections(r)
        n_unique = 2 * r.n_skin_points - 2
        for j in range(n_unique):
            sid = s.surface_skin_base + r.ids.rib_index * s.surface_skin_stride + j
            out.append((f"Surface {sid}", {
                "component": "skin", "bay": bay, "y": y_mid, "segment": j,
                "surface": "upper" if j < r.n_skin_points - 1 else "lower",
                "section": seg_section.get((j, (j + 1) % n_unique)),
            }))
    return out


def _zone_group_commands(wing: Wing) -> list[str]:
    """One Patran group per property zone, holding the entities whose
    final (last matching) zone it is."""
    from ..zones import resolve_zone

    fea = wing.fea_properties
    zones = fea.zones if fea is not None else []
    if not zones:
        return []
    members: dict[str, list[str]] = {z.name: [] for z in zones}
    for entity, tags in zone_entities(wing):
        z = resolve_zone(zones, tags)
        if z is not None:
            members[z.name].append(entity)
    cmds = ["#Property zones\n"]
    for z in zones:
        group = f"{GROUP_ZONE_PREFIX}{z.name}"
        cmds.append(f'ga_group_create( "{group}" )\n')
        for entity in members[z.name]:
            cmds.append(f'ga_group_entity_add( "{group}", "{entity}" )\n')
    return cmds
