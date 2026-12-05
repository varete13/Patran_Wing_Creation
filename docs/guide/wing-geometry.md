# Wing geometry

![Planform and front view of the demo wing](../img/planform.png)

Top: chord, sweep (LE offset) and the two spars along the semi-span, with the
rib stations.  Bottom: rib stations seen from the front, following the
dihedral elevation.

## Wing parameters

All parameters are fields of `WingConfig`; `Wing(**params)` is shorthand for `Wing(WingConfig(**params))`.  The config is frozen — derive variants with `dataclasses.replace(cfg, n_ribs=12)` and build a new `Wing`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `airfoil` | `Airfoil` \| spec | Single airfoil for all stations: NACA code, `.dat` path, `{"type": "cst", …}` or an `Airfoil`. Mutually exclusive with `airfoil_distribution`. See [Airfoils](#airfoils). |
| `airfoil_distribution` | `dict[float, Airfoil \| spec]` | `{y: airfoil}` covering `[0, span]` — profile interpolated between stations. |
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
| `wall_thickness` | `list[float]` \| `dict[float, list[float]]` \| `None` | Wall thickness per section (LE, box, TE). `list` → constant; `dict` → interpolated along span. See [Hollow ribs](ribs.md#hollow-ribs). |
| `inner_cuts` | `list[tuple[int,int]]` \| `dict[int, list[tuple[int,int]]]` \| `None` | Additional geometry cuts within sections. See [Inner cuts](ribs.md#inner-cuts). |
| `inner_cuts_xc` | `list[tuple[float,float]]` \| `dict[int, list[…]]` \| `None` | Same cuts given as `(x/c upper, x/c lower)`; independent of `n_skin_points`. Mutually exclusive with `inner_cuts`. See [Cuts in x/c](ribs.md#cuts-in-xc). |
| `exact_structure_stations` | `bool` | Insert spar, stringer and x/c-cut positions into the chordwise stations so they land exactly on profile nodes (default `False`: snap to the nearest node). |
| `cut_wall_thickness` | `list[float]` \| `dict[float, list[float]]` \| `None` | Wall thickness for inner-cut sub-sections. Same dual format as `wall_thickness`. |
| `wall_thickness_kind` | `"linear"` \| `"quadratic"` \| `"cubic"` \| … | `scipy.interp1d` `kind` for spanwise wall-thickness interpolation. |
| `cut_wall_thickness_kind` | same as above | Interpolation kind for cut wall thickness. |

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

NACA-only distributions interpolate the NACA parameters; mixed distributions
blend the surface coordinates between the neighbouring stations.

## Airfoils

| Spec | Airfoil |
|------|---------|
| `"2412"` | `NACAAirfoil` (4-digit) |
| `"profiles/rae2822.dat"` or `{"type": "file", "path": …}` | `CoordinateAirfoil` (Selig or Lednicer `.dat`) |
| `{"type": "coordinates", "x": […], "y": […]}` | `CoordinateAirfoil` from arrays (how `.dat` airfoils are stored in the JSON) |
| `{"type": "cst", "upper": […], "lower": […], "te_thickness": 0.0}` | `CSTAirfoil` (Kulfan) |

## Rib stations and exact structure

```python
wing = Wing(
    airfoil_distribution={0: "4415", span: "profiles/tip.dat"},
    rib_stations=[0.0, 1.0, 2.5, 5.0, 8.0, span],   # uneven ribs
    exact_structure_stations=True,                  # spars/stringers on nodes
    ...
)
```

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
