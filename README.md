# Patran Wing Creation

Parametric NACA 4-digit wing geometry generator for Nastran/Patran FEA.
Generates rib profiles, spar and stringer geometry, and exports to **Patran SES session files** (`.ses`) or **Nastran BDF** (`.bdf`).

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
│   └── generate_*_diagram.py      # Mesh proposal figures
├── legacy/                        # Original monolithic script and prototypes
└── tests/                         # pytest suite
```

---

## Architecture

```
 WingConfig  (validated, frozen, JSON + schema_version)
     │
     ▼
 Wing ──► Rib × n_ribs        profile, spar/stringer snapping, cavities, cuts
               │
               ▼
     Rib.section_loops()      single definition of the rib faces
               │              (LE / Box… / TE or inner-cut sub-sections)
       ┌───────┴─────────┐
       ▼                 ▼
   save_ses          build_fe_model ──► FEModel (tagged nodes/elements)
 (Patran geometry)                          │
                                            ▼
                                     write_bdf / save_bdf
                                     (Nastran BDF)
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

```
  Planform  (top view — schematic, not to scale)

       root (y = 0)                                     tip (y = b)
       (chord = c₀)                                 (chord = c_tip)

  LE   ●──────────────────────────────────────────────────●   ← LE (swept aft)
       │╲                                              ╱  │
       │  ─────────────────────────────────────────── │   ← front spar  (0.20 c)
       │    ╲                                       ╱ │
       │      ───────────────────────────────────── │   ← rear spar   (0.65 c)
       │   │    │    │    │    │    │    │    │    │ │   ← rib stations
  TE   ●──────────────────────────────────────────────────●   ← TE (tapered)
```

The diagonals (╲ ╱) indicate that each spar spans the full half-span but is
shorter in the chord direction at the tip due to taper.

```
  Elevation  (side view, looking inboard → outboard)

   z (elevation)
   ↑             rib n-1 (tip)
   │            ╱
   │    rib 1  ╱  dihedral angle
   │          ╱
   ●─────────╱───────────────────────────────────────── y (span)
   rib 0 (root)
```

---

## Wing parameters

All parameters are fields of `WingConfig`; `Wing(**params)` is shorthand for `Wing(WingConfig(**params))`.  The config is frozen — derive variants with `dataclasses.replace(cfg, n_ribs=12)` and build a new `Wing`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `airfoil` | `NACAAirfoil` | Single airfoil for all stations. Mutually exclusive with `airfoil_distribution`. |
| `airfoil_distribution` | `dict[float, str]` | `{y: "NACA_code"}` — profile interpolated between stations. |
| `span` | `float` | Semi-span in metres. |
| `n_ribs` | `int` | Number of evenly-spaced rib stations root → tip. |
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

---

## Hollow ribs

Each rib is split into **three structural sections** by the spar planes.
Each section can have an independent wall thickness:

```
  Rib cross-section  (front view, spars at 0.20 c and 0.65 c)

           ●──────────────────────────────────────────────────────●
          ╱                                                         ╲
         ╱   ┌────────┐             ┌──────────────┐   ┌────────┐   ╲
        ●    │        │             │              │   │        │    ●
        │    │  void  │             │     void     │   │  void  │    │
        ●    │        │             │              │   │        │    ●
         ╲   └────────┘             └──────────────┘   └────────┘   ╱
          ╲                                                         ╱
           ●──────────────────────────────────────────────────────●
           │        │                             │               │
          LE      0.20 c                        0.65 c           TE
           │← LE section →│←────── spar box ─────→│← TE section →│
```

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

```
  Profile index convention  (N = n_skin_points, total grid points = 2N-2)

  ╭──── upper surface: 0, 1, 2, …, N-2, N-1 ────╮
  ●─────────────────────────────────────────────────●
 ╱  0 (LE)                               N-1 (TE)    ╲
●                                                      ●
 ╲  2N-3 (near LE)              N (near TE)           ╱
  ●─────────────────────────────────────────────────●
  ╰──── lower surface: N, N+1, …, 2N-4, 2N-3 ─────╯

  Both indices of a cut pair must lie in the SAME section:
  ┌────────────────┬────────────────────────────────────────────┐
  │ Section        │ Typical index range (cosine, N ≈ 25)       │
  ├────────────────┼────────────────────────────────────────────┤
  │ LE  (upper)    │ 0 … i_spar0                                │
  │ Box (upper)    │ i_spar0+1 … i_spar1                        │
  │ TE  (upper)    │ i_spar1+1 … N-1                            │
  │ TE  (lower)    │ N … j_spar1                                │
  │ Box (lower)    │ j_spar1+1 … j_spar0                        │
  │ LE  (lower)    │ j_spar0+1 … 2N-3                           │
  └────────────────┴────────────────────────────────────────────┘
  Use Wing.section_map_plot() to identify exact boundaries.
```

Indices are **local profile indices** (0-based, shared by all ribs):

```python
# Global mode — same cuts on every rib
wing = Wing(..., inner_cuts=[(2, 43)])

# Per-rib mode — different cuts per rib
wing = Wing(..., inner_cuts={
    0: [(2, 43)],    # root rib
    5: [(3, 41)],    # rib index 5
})
```

Use `Wing.section_map_plot()` to identify local indices visually before constructing the wing:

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
| `skin` | CQUAD4 | 3 | `bay`, `span_div`, `surface` (upper/lower), `section` |
| `stringer` | CBAR | 4 | `bay`, `stringer`, `span_div` |

The SES file writes four Patran groups:

| Group name | Contents |
|------------|----------|
| `Secciones_Ala` | Rib trimmed surfaces |
| `Tramos_Largueros` | Spar lines and panels |
| `Tramos_Largerillos` | Stringer lines |
| `Secciones_Piel` | Skin quad-panel surfaces |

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
```

`main.py` loads the demo wings (constant profile, variable profile, cosine spacing, hollow ribs, inner cuts, combined) from `configs/wing_demos.json` and exports a `.ses.01` file for each, plus a BDF example.
