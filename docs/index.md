# Patran Wing Creation

Parametric NACA 4-digit wing geometry generator for Nastran/Patran FEA.
Generates rib profiles, spar and stringer geometry, and exports to **Patran SES session files** (`.ses`) or **Nastran BDF** (`.bdf`).

<figure markdown="span">
  ![FE model of a tapered wing with hollow ribs, spars, lower skin and stringers](img/wing_fem.png){ width="80%" }
</figure>
<figure markdown="span">
  ![Rotating view of the wing FE model](img/wing_orbit.gif){ width="45%" }
</figure>

## Features

- **NACA 4-digit airfoils** with full upper/lower surface discretisation.
- **Variable airfoil along the span** — NACA parameters are linearly interpolated between user-defined stations.
- **Spanwise distributions** for chord, sweep offset, twist and dihedral elevation (all driven by `scipy.interpolate.interp1d`).
- **Uniform or cosine point spacing** — cosine clusters points near the leading and trailing edges.
- **Automatic minimum-spacing filter** — removes profile points that would be closer than a physical threshold at the smallest chord station.
- **Entity budget solver** (`Wing.max_skin_points`) — computes the maximum skin resolution that keeps total entities within a Patran limit.
- **Hollow ribs** — each structural section (LE, spar box, TE) gets an independent wall thickness, constant or interpolated along the span.
- **Inner cuts** — subdivide any section of every rib or individual ribs with additional geometry lines.
- **Hollow cut sub-sections** — independent wall thickness per section for cut geometry.
- **Section map plot** (`Wing.section_map_plot`) — interactive colour-coded plot of local profile indices to assist in choosing `inner_cuts` pairs.
- **Patran SES export** — grids, PWL curves, trimmed surfaces, spar/stringer lines and skin quad panels written as Patran session commands.
- **Nastran BDF export** — full shell/bar mesh (MAT1, PSHELL, PBAR, GRID, CQUAD4, CBAR) built on a neutral, tagged `FEModel` (rib faces incl. inner-cut sub-sections, spar webs, skin panels, stringers).
- **Single source of truth** — every parameter lives in the immutable, validated `WingConfig`, serialised to versioned JSON (`schema_version`).
- **Automatic ID management** — collision-free numbering: SES IDs scale with rib count and skin resolution, FE node/element groups are allocated in non-overlapping blocks.

## Where to go next

| Page | What it covers |
|------|----------------|
| [Getting started](getting-started.md) | Install, quick start, running the examples |
| [Wing geometry](guide/wing-geometry.md) | `WingConfig` parameters, variable airfoil, entity budget |
| [Hollow ribs & inner cuts](guide/ribs.md) | Wall thickness per section, profile index convention, cuts |
| [Exports (SES / BDF)](guide/exports.md) | Patran session files, Nastran mesh, tags, groups |
| [Nastran ID scheme](guide/ids.md) | How grid, surface and element IDs are allocated |
| [JSON & logging](guide/serialisation.md) | Saving/loading wings, `schema_version`, debug output |
| [Architecture](architecture.md) | Package layout, data flow and how to extend it |
