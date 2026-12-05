# Hollow ribs & inner cuts

## Hollow ribs

Each rib is split into **three structural sections** by the spar planes.
Each section can have an independent wall thickness:

![Root rib: hollow sections (top) and hollow inner-cut sub-sections (bottom)](../img/rib_section.png)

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

## Inner cuts

Subdivide any section with additional profile curves.
The `inner_cuts` parameter takes **local profile indices** (0-based):

![Section map: local profile indices coloured by section](../img/section_map.png)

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

### Cuts in x/c

`inner_cuts_xc` defines the same cuts in chord fractions,
`(x/c on the upper surface, x/c on the lower surface)`, so they do not move
when `n_skin_points` changes.  With `exact_structure_stations=True` the cut
lands exactly at those positions; otherwise it snaps to the nearest node.

```python
wing = Wing(..., inner_cuts_xc=[(0.08, 0.12)], exact_structure_stations=True)
wing = Wing(..., inner_cuts_xc={0: [(0.1, 0.1)], 2: [(0.4, 0.45)]})  # per rib
```
