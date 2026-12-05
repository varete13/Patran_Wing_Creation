# Wing geometry

![Planform and front view of the demo wing](../img/planform.png)

Top: chord, sweep (LE offset) and the two spars along the semi-span, with the
rib stations.  Bottom: rib stations seen from the front, following the
dihedral elevation.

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
| `wall_thickness` | `list[float]` \| `dict[float, list[float]]` \| `None` | Wall thickness per section (LE, box, TE). `list` → constant; `dict` → interpolated along span. See [Hollow ribs](ribs.md#hollow-ribs). |
| `inner_cuts` | `list[tuple[int,int]]` \| `dict[int, list[tuple[int,int]]]` \| `None` | Additional geometry cuts within sections. See [Inner cuts](ribs.md#inner-cuts). |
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
