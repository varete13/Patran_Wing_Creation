# Patran Wing Creation

Parametric NACA 4-digit wing geometry generator for Nastran/Patran FEA.
Generates rib profiles, spar and stringer geometry, and exports to **Patran SES session files** (`.ses`) or **Nastran BDF** (`.bdf`).

<p align="center">
  <img src="docs/img/wing_fem.png" alt="FE model of a tapered wing with hollow ribs, spars, lower skin and stringers" width="80%">
</p>
<p align="center">
  <img src="docs/img/wing_orbit.gif" alt="Rotating view of the wing FE model" width="45%">
</p>

---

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

---

## Project structure

```
Patran_Wing_Creation/
├── main.py                        # Usage examples (run directly)
├── pyproject.toml                 # Package metadata and dependencies
├── configs/
│   └── wing_demos.json            # Demo wing definitions (Wing.from_demos)
├── perfilador/
│   ├── airfoil.py                 # NACAAirfoil — geometry & section properties
│   ├── rib.py                     # Rib — single cross-section
│   ├── wing.py                    # Wing — full parametric wing
│   ├── wing_config.py             # WingConfig — validated parameters
│   ├── fea_props.py               # FEAProperties — materials / sections
│   ├── geometry.py                # offset_polygon, hollow_rib_sections, …
│   ├── plotting.py                # plot_3d_view, plot_side_view, plot_rib, …
│   ├── id_manager.py              # IDManager, IDScheme, RibIDs
│   ├── fem/
│   │   ├── model.py               # FEModel, Node, Element, Material, properties
│   │   ├── builder.py             # build_fe_model(wing, fea, …)
│   │   ├── ids.py                 # IDAllocator — block ID allocation
│   │   └── resample.py            # contour resampling for rib meshes
│   └── exporters/
│       ├── ses.py                 # save_ses — Patran session file
│       └── bdf.py                 # write_bdf / save_bdf — Nastran BDF writer
├── scripts/
│   ├── generate_configs.py        # (Re)build configs/wing_demos.json
│   ├── run_ses_in_patran.py       # Play a .ses.01 in a running Patran (GUI)
│   ├── generate_readme_figures.py # Rebuild the figures in docs/img/
│   └── generate_*_diagram.py      # Mesh proposal figures
├── docs/img/                      # README figures (generated)
├── legacy/                        # Original monolithic script and prototypes
└── tests/                         # pytest suite
```

---

## Architecture

```mermaid
flowchart TD
    CFG["WingConfig<br/><i>validated, frozen, JSON + schema_version</i>"] --> W[Wing]
    W --> R["Rib × n_ribs<br/><i>profile, spar/stringer snapping, cavities, cuts</i>"]
    R --> SL["Rib.section_loops()<br/><i>single definition of the rib faces</i>"]
    SL --> SES["save_ses"]
    SL --> FEB["build_fe_model"]
    FEB --> FEM["FEModel<br/><i>tagged nodes / elements</i>"]
    FEM --> BDF["write_bdf / save_bdf"]
    SES --> PAT(["Patran<br/>.ses geometry"])
    BDF --> NAS(["Nastran<br/>.bdf mesh → SOL 101"])
```

* **Adding a wing parameter**: add the field (validation / serialisation)
  to `WingConfig`, consume it in `Wing`/`Rib`.
* **Adding a rib-face feature**: change `Rib.section_loops()` /
  `section_inner_profiles()`; both SES and BDF pick it up.
* **Adding an output format** (Abaqus, VTK, …): write a new writer over
  `FEModel`; the mesh is built once in `perfilador.fem`.

---

## Requirements

| Package | Purpose |
|---------|---------|
| `numpy` | Array maths |
| `scipy` | Spanwise interpolation (`interp1d`) and cross-section integrals |
| `matplotlib` | Visualisation |
| `shapely` | Polygon offset for hollow ribs |
| `pyNastran` *(dev)* | Reading BDF files back in the test suite |
| `pytest` *(dev)* | Test suite |
| `pyvista` *(docs)* | 3-D renders of the FE model for the README |

Install (editable, with test dependencies):

```bash
pip install -e .[dev]
# optional, only for scripts/run_ses_in_patran.py
pip install -e .[patran-gui]
```

---

## Quick start

```python
import numpy as np
from perfilador import NACAAirfoil, Wing, save_ses, plot_3d_view
import matplotlib.pyplot as plt

span = 35.0

wing = Wing(
    airfoil=NACAAirfoil("6412"),
    span=span,
    n_ribs=10,
    spar_positions=[0.2, 0.65],
    stringer_positions=np.linspace(0.05, 0.8, 8),
    chord_distribution=([0, 5.18, span], [9, 7, 2]),
    offset_distribution=([0, 5.18, span], [0, 2.42, 13.06]),
    twist_distribution=([0, span], [np.deg2rad(2), -np.deg2rad(4)]),
    elevation_distribution=([0, span], [0, span * np.sin(6 * np.pi / 180)]),
    n_skin_points=20,
)

_, ax = plt.subplots(subplot_kw={"projection": "3d"})
plot_3d_view(wing, ax)
plt.show()

save_ses(wing, "my_wing.ses.01")
```

---

## Wing geometry

![Planform and front view of the demo wing](docs/img/planform.png)

Top: chord, sweep (LE offset) and the two spars along the semi-span, with the
rib stations.  Bottom: rib stations seen from the front, following the
dihedral elevation.

---

## Wing parameters

All parameters are fields of `WingConfig`; `Wing(**params)` is shorthand for `Wing(WingConfig(**params))`.  The config is frozen — derive variants with `dataclasses.replace(cfg, n_ribs=12)` and build a new `Wing`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `airfoil` | `Airfoil` \| spec | Single airfoil for all stations: NACA code, `.dat` path, `{"type": "cst", …}` or an `Airfoil`. Mutually exclusive with `airfoil_distribution`. |
| `airfoil_distribution` | `dict[float, Airfoil \| spec]` | `{y: airfoil}` covering `[0, span]` — profile interpolated between stations (see below). |
| `span` | `float` | Semi-span in metres. |
| `n_ribs` | `int` | Number of evenly-spaced rib stations root → tip. Optional with `rib_stations`. |
| `rib_stations` | `list[float]` \| `None` | Explicit spanwise rib positions (m), strictly increasing within `[0, span]`. |
| `spar_positions` | `list[float]` | Chordwise spar positions as fraction of chord (0–1). |
| `stringer_positions` | `array-like` | Chordwise stringer positions as fraction of chord (0–1). |
| `chord_distribution` | `([y…], [c…])` | Chord length (m) vs spanwise station. |
| `offset_distribution` | `([y…], [x…])` | Leading-edge sweep offset (m) vs spanwise station. |
| `twist_distribution` | `([y…], [θ…])` | Geometric twist (rad) vs spanwise station. |
| `elevation_distribution` | `([y…], [z…])` | Dihedral elevation (m) vs spanwise station. |
| `n_skin_points` | `int` | Discretisation points per surface side (default `100`). |
| `point_spacing` | `"uniform"` \| `"cosine"` | Cosine clusters points near LE/TE. |
| `min_point_spacing` | `float` \| `None` | Minimum physical distance (m) between profile points. `None` disables. Default `0.005`. |
| `wall_thickness` | `list[float]` \| `dict[float, list[float]]` \| `None` | Wall thickness per section (LE, box, TE). `list` → constant; `dict` → interpolated along span. |
| `inner_cuts` | `list[tuple[int,int]]` \| `dict[int, list[tuple[int,int]]]` \| `None` | Additional geometry cuts within sections. See below. |
| `inner_cuts_xc` | `list[tuple[float,float]]` \| `dict[int, list[…]]` \| `None` | Same cuts given as `(x/c upper, x/c lower)`; independent of `n_skin_points`. Mutually exclusive with `inner_cuts`. |
| `exact_structure_stations` | `bool` | Insert spar, stringer and x/c-cut positions into the chordwise stations so they land exactly on profile nodes (default `False`: snap to the nearest node). |
| `cut_wall_thickness` | `list[float]` \| `dict[float, list[float]]` \| `None` | Wall thickness for inner-cut sub-sections. Same dual format as `wall_thickness`. |
| `wall_thickness_kind` | `"linear"` \| `"quadratic"` \| `"cubic"` \| … | `scipy.interp1d` `kind` for spanwise wall-thickness interpolation. |
| `cut_wall_thickness_kind` | same as above | Interpolation kind for cut wall thickness. |

---

## Variable airfoil

Profiles transition smoothly between any number of spanwise stations:

```python
wing = Wing(
    airfoil_distribution={
        0:        "6415",   # root  — thick, high camber
        span / 2: "4412",   # mid
        span:     "2409",   # tip   — thin, low camber
    },
    ...
)
```

NACA-only distributions interpolate the NACA parameters.  Any other airfoil
can be used too, and mixed distributions blend the surface coordinates:

| Spec | Airfoil |
|------|---------|
| `"2412"` | `NACAAirfoil` (4-digit) |
| `"profiles/rae2822.dat"` or `{"type": "file", "path": …}` | `CoordinateAirfoil` (Selig or Lednicer `.dat`) |
| `{"type": "coordinates", "x": […], "y": […]}` | `CoordinateAirfoil` from arrays (how `.dat` airfoils are stored in the JSON) |
| `{"type": "cst", "upper": […], "lower": […], "te_thickness": 0.0}` | `CSTAirfoil` (Kulfan) |

```python
wing = Wing(
    airfoil_distribution={0: "4415", span: "profiles/tip.dat"},
    rib_stations=[0.0, 1.0, 2.5, 5.0, 8.0, span],   # uneven ribs
    exact_structure_stations=True,                  # spars on nodes
    inner_cuts_xc=[(0.08, 0.12)],                   # cut in x/c
    ...
)
```

---

## Hollow ribs

Each rib is split into **three structural sections** by the spar planes.
Each section can have an independent wall thickness:

![Root rib: hollow sections (top) and hollow inner-cut sub-sections (bottom)](docs/img/rib_section.png)

`wall_thickness=[t_LE, t_box, t_TE]` sets the wall thickness (m) for each
section. Setting a section's thickness to `None` or omitting a value leaves
it solid.

One thickness value per structural section (LE → spar box → TE):

```python
# Constant along the span
wing = Wing(..., wall_thickness=[0.08, 0.10, 0.06])

# Tapered from root to tip
wing = Wing(..., wall_thickness={
    0:    [0.10, 0.12, 0.08],   # root
    span: [0.04, 0.05, 0.03],   # tip
})
```

---

## Inner cuts

Subdivide any section with additional profile curves.
The `inner_cuts` parameter takes **local profile indices** (0-based):

![Section map: local profile indices coloured by section](docs/img/section_map.png)

```
  Profile index convention   (N = effective n_skin_points, 2N-2 points in total)

                 upper surface: 0 → N-1  (LE → TE)
         1   2   3   …                         …   N-2
  0 ●───●───●───●──────────────────────────────────●───● N-1
 (LE)                                                  (TE)
      ●───●───●──────────────────────────────────●───● N
    2N-3 2N-4  …                               …   N+1
                 lower surface: N → 2N-3  (TE → LE)
```

`N` is the **effective** number of points per side, `wing.n_skin_points`, which
can be lower than the requested `config.n_skin_points` after the
`min_point_spacing` filter (e.g. `wing_cuts_hollow_var_fine` asks for 50 and
gets 48).

Each spar meets the profile at one upper index (`i_s0`, `i_s1`, …) and one lower
index (`j_s0`, `j_s1`, …).  A spar point belongs to the section **on its LE
side**, so the sections own these local indices:

| Section | Upper surface | Lower surface | NACA 6412, spars 0.20 / 0.65, N = 25 cosine |
|---------|---------------|---------------|---------------------------------------------|
| LE  | `0 … i_s0`        | `j_s0 … 2N-3`     | 0–7 and 41–47 |
| Box | `i_s0+1 … i_s1`   | `j_s1 … j_s0-1`   | 8–14 and 34–40 |
| TE  | `i_s1+1 … N-1`    | `N … j_s1-1`      | 15–24 and 25–33 |

Both indices of a cut pair must lie in the **same section**; otherwise `Wing`
raises a `ValueError`.  The boundaries move with `n_skin_points`,
`point_spacing`, the airfoil and the spar positions, so always check them with
`Wing.section_map_plot()` (shown above for the example in the last column).

Indices are **local profile indices** (0-based, shared by all ribs):

```python
# Indices valid for the example above (NACA 6412, N = 25 cosine): LE section.

# Global mode — same cuts on every rib
wing = Wing(..., inner_cuts=[(2, 43)])

# Per-rib mode — different cuts per rib
wing = Wing(..., inner_cuts={
    0: [(2, 43)],    # root rib
    5: [(3, 41)],    # rib index 5 (41 is the front-spar lower point, owned by LE)
})
```

Use `Wing.section_map_plot()` to identify local indices visually before constructing the wing.
Pass the **effective** `n_skin_points` (`wing.n_skin_points`) if the
`min_point_spacing` filter removed points:

```python
Wing.section_map_plot(
    airfoil=NACAAirfoil("6412"),
    spar_positions=[0.2, 0.65],
    stringer_positions=np.linspace(0.05, 0.8, 8),
    n_skin_points=25,
    point_spacing="cosine",
)
plt.show()
```

---

## Entity budget

Find the largest `n_skin_points` that stays within a Patran entity limit:

```python
n_sp = Wing.max_skin_points(
    n_ribs=10,
    n_spars=2,
    n_stringers=8,
    max_entities=1_190,
)
```

---

## Exports

```python
from perfilador import save_ses, save_bdf, build_fe_model, write_bdf, FEAProperties

save_ses(wing, "output.ses.01")                      # Patran session file (geometry)

model = save_bdf(wing, "output.bdf", FEAProperties(), # Nastran BDF (mesh)
                 n_rib_layers=2, n_span_div=2)

# or in two steps, keeping the neutral model
model = build_fe_model(wing, FEAProperties(), n_rib_layers=2, n_span_div=2)
write_bdf(model, "output.bdf")
```

![Close-up of the FE mesh at the wing root](docs/img/wing_fem_root.png)

Every node and element of the `FEModel` carries semantic tags, so loads,
property changes or results can be mapped back to the structure:

```python
model.select(component="skin", bay=0)               # skin panels of the first bay
model.select(component="rib", rib=3, section="Box") # rib 3, spar-box face
model.select(component="spar", spar=1)              # rear-spar webs
model.element_counts()   # {'CQUAD4:rib': …, 'CQUAD4:skin': …, 'CBAR:stringer': …}
```

| Component | Element | PID | Tags |
|-----------|---------|-----|------|
| `rib` | CQUAD4 | 1 | `rib`, `section`, `sub`, `layer` |
| `spar` | CQUAD4 | 2 | `bay`, `spar`, `span_div` |
| `skin` | CQUAD4 | 3 | `bay`, `span_div`, `segment`, `surface` (upper/lower), `section` |
| `stringer` | CBAR | 4 | `bay`, `stringer`, `span_div` |

The SES file writes four Patran groups:

| Group name | Contents |
|------------|----------|
| `Secciones_Ala` | Rib trimmed surfaces |
| `Tramos_Largueros` | Spar lines and panels |
| `Tramos_Largerillos` | Stringer lines |
| `Secciones_Piel` | Skin quad-panel surfaces |
| `Zona_<name>` | One per property zone (see below) |

Selectors accept a scalar, a list (any of) or a `{"min": …, "max": …}` range:
`model.select(component="skin", bay={"max": 2}, section=["LE", "Box"])`.

### Property zones

A **property zone** is a sub-group of one main group (`rib`, `spar`, `skin`,
`stringer`) with its own properties.  Zones live in `FEAProperties.zones`, are
saved in the JSON and apply to both outputs:

* BDF — zone *k* gets PID `101 + k` (and MID `101 + k` if it overrides the
  material); its elements carry the tag `zone`;
* SES — a Patran group `Zona_<name>` with the zone's surfaces / lines.

```python
fea = FEAProperties(zones=[
    {"name": "skin_root",   "component": "skin", "where": {"bay": {"max": 2}}, "t": 0.005},
    {"name": "box_top_0",   "component": "skin",
     "where": {"bay": 0, "section": "Box", "surface": "upper"}, "t": 0.007, "E": 72e9},
    {"name": "box_ribs",    "component": "rib", "where": {"section": "Box"}, "t": 0.004},
    {"name": "front_spar",  "component": "spar", "where": {"spar": 0}, "t": 0.006},
    {"name": "str_root",    "component": "stringer", "where": {"bay": [0, 1]}, "A": 2e-4},
])
```

| Component | Selector tags | Overridable |
|-----------|---------------|-------------|
| `rib` | `rib`, `section`, `sub` | `t`, `E`, `nu`, `rho` |
| `spar` | `bay`, `spar` | `t`, `E`, `nu`, `rho` |
| `skin` | `bay`, `segment`, `surface`, `section` | `t`, `E`, `nu`, `rho` |
| `stringer` | `bay`, `stringer` | `A`, `I1`, `I2`, `J`, `E`, `nu`, `rho` |

Unset fields inherit the component's base values; when zones overlap the
**last one wins**.  Mesh-only tags (`layer`, `span_div`) are not allowed, so
the zones in the SES and in the BDF select exactly the same structure.

---

## Nastran ID scheme

SES geometry (and the outer profile GRIDs of the BDF, which share the same IDs):

| Entity | Base | Stride |
|--------|------|--------|
| Grid points (outer) | 100 000 | 1 000 per rib |
| Grid points (inner, SES) | 200 000 | 1 000 per rib |
| Rib surfaces | 1 000 | 10 per rib |
| Spar panel surfaces | 2 000 | 10 per rib |
| Skin panel surfaces | 30 000 | 100 per rib pair |

Strides are automatically widened if the skin resolution or rib count would cause collisions.

FE model (BDF): after the outer profile GRIDs, each group gets its own
contiguous block starting at the next round boundary above the previous one
(`perfilador.fem.ids.next_block`), so ranges never overlap whatever the size:

| Group | Typical first ID |
|-------|------------------|
| Rib inner/ring GRIDs | 200 001 |
| Spanwise interpolated GRIDs | 300 001 |
| Rib / spar / skin / stringer elements | 10 001 / 20 001 / 30 001 / … |

---

## Debug output

Entity summaries and geometry-collapse warnings are routed to Python's `logging` module at `DEBUG` level. To enable them:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

---

## JSON serialisation

Any `Wing` can be saved to a JSON file and reloaded later without touching
the Python source:

```python
# Save
wing.to_json("configs/my_wing.json")

# Load — identical geometry, same Nastran IDs
wing2 = Wing.from_json("configs/my_wing.json")

# Or work with plain dicts
d = wing.to_dict()           # JSON-serialisable dict
wing3 = Wing.from_dict(d)
```

Serialisation is implemented by `WingConfig.to_dict()` / `WingConfig.from_dict()`
(`wing.to_dict()` is `wing.config.to_dict()`).  The JSON stores every parameter
as validated (`n_skin_points` is the **requested** value, so `min_point_spacing`
filtering is re-applied identically on reload).  Numpy arrays are stored as plain
lists; float-keyed dicts (e.g. `wall_thickness`, `airfoil_distribution`) use string
keys to comply with JSON.

Files carry a `schema_version` (currently `1`).  Files without it (written by
older versions) load as version 0; files from a newer version are rejected with a
clear error, and unknown keys raise instead of being silently ignored.

```json
{
  "schema_version": 1,
  "airfoil": "6412",
  "span": 35.0,
  "n_ribs": 10,
  "spar_positions": [0.2, 0.65],
  "chord_distribution": {"y": [0, 5.18, 35.0], "values": [9, 7, 2]},
  "wall_thickness": {"0": [0.10, 0.12, 0.08], "35.0": [0.05, 0.05, 0.05]},
  "inner_cuts": [[2, 43]],
  ...
}
```

No extra dependencies — uses only Python's standard `json` and `pathlib`.

---

## Running the examples

```bash
python scripts/generate_configs.py   # refresh configs/wing_demos.json
python main.py                       # plots + SES/BDF exports
python -m pytest                     # test suite

pip install -e .[docs]
python scripts/generate_readme_figures.py   # rebuild docs/img/ (xvfb-run -a … when headless)
```

`main.py` loads the demo wings (constant profile, variable profile, cosine spacing, hollow ribs, inner cuts, combined) from `configs/wing_demos.json` and exports a `.ses.01` file for each, plus a BDF example.
