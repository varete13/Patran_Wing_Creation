# Static analysis (SOL 101)

`perfilador.analysis` turns the FE model into a runnable linear-static deck.
It only uses cards shared by **MSC Nastran, Simcenter Nastran and MYSTRAN**
(`SPC1`, `FORCE`, `GRAV`, `LOAD`, `PARAM`), so the same deck runs on any of
them.

```python
from perfilador import build_fe_model
from perfilador.analysis import (G0, LoadCase, SpanwiseLift, StaticAnalysis,
                                 write_sol101, run_solver, read_static_results)

model = build_fe_model(wing, n_span_div=4)
analysis = StaticAnalysis([
    LoadCase("lift-off n=1.2",
             lift=SpanwiseLift(total=1.2 * MTOW * G0 / 2, chordwise="triangular"),
             load_factor=1.2),
])
write_sol101(model, wing, analysis, "wing.bdf")
op2 = run_solver("wing.bdf", "mystran")          # or "nastran"
results = read_static_results(op2)               # {subcase: StaticResults}
```

| Piece | What it does |
|-------|--------------|
| `SpanwiseLift` | Lift on the half wing: `elliptic`, `uniform` or tabulated spanwise shape; `uniform` or `triangular` (centre of pressure at c/3) chordwise; `upper_fraction` split between skins.  Converted to nodal `FORCE` cards on the skin, rescaled to the exact total. |
| `LoadCase.load_factor` | Inertia of the structure, `n·g` downwards (`GRAV`). |
| `StaticAnalysis` | Subcases, root clamp (`SPC1 123456` on every node of the root rib), `PARAM,POST,-1` (OP2) and `PARAM,AUTOSPC,YES` (shell drilling DOF). |
| `run_solver` | Runs the solver in the deck folder; the executable comes from `MYSTRAN_EXE` / `NASTRAN_EXE` or the `PATH`.  Fails on `FATAL` messages. |
| `read_static_results` | Displacements, SPC forces, shell von Mises and bar axial stress per subcase, keyed by the model IDs (use the element tags to post-process). |

Set IDs: `SPC = 1`; load case *k* uses `LOAD = 100k`, lift `FORCE` set
`100k+1` and `GRAV` set `100k+2`.

## Example: take-off of `wing_const`

`scripts/takeoff_sol101.py` runs the simplest demo wing (NACA 6412, 35 m
semi-span, ~350 m² for both wings) as an airliner of that size:

* MTOW 230 t; subcase 1 lift-off / climb **n = 1.2**, subcase 2
  flaps-extended manoeuvre limit **n = 2.0** (CS 25.345);
* elliptic lift, triangular chordwise, 65 % upper / 35 % lower skin;
  inertia relief of the structure only (no fuel / engine: conservative);
* realistic stringering on top of the demo geometry: 18 Z-stringers per
  cover, only inside the wing box, exactly on profile nodes
  (`exact_structure_stations`); every other stringer runs out where the
  pitch drops below 12 cm (y ≈ 19.4 m);
* quick fully-stressed pre-design for the n = 2.5 manoeuvre through
  [property zones](zones.md) by `y`: box covers 28 → 4 mm, Z-stringers
  26.5 → 2 cm², spar webs 11 → 4 mm, LE/TE skins 3 → 2 mm, ribs 5 → 3 mm
  (7075-T6 / 2024-T3).

```bash
python scripts/plot_takeoff_sizing.py out_takeoff   # true-scale sizing drawings
```

![Sections at true scale](../img/takeoff_sizing_sections.png)

![Sizing along the span](../img/takeoff_sizing_planform.png)

```bash
MYSTRAN_EXE=/path/to/mystran python scripts/takeoff_sol101.py --plots --out out_takeoff
```

Results with MYSTRAN 19.0 (4 412 grids, 5 704 elements, ≈ 20 s):

| | n = 1.2 | n = 2.0 |
|---|---|---|
| Equilibrium error (reactions vs. applied) | 5·10⁻⁷ | 5·10⁻⁷ |
| Root moment: reactions / analytic | 18.00 / 18.02 MN·m | 29.99 / 30.03 MN·m |
| Tip deflection | 3.0 m (8.5 % span) | 5.0 m (14.2 % span) |
| Skin von Mises, max / 95th pct | 175 / 133 MPa | 292 / 222 MPa |
| Spar webs / ribs, max von Mises | 80 / 62 MPa | 133 / 103 MPa |
| Stringer axial (upper / lower) | −133 / +138 MPa | −221 / +231 MPa |

Structural mass 16.9 t per half wing (≈ 15 % of MTOW for the pair, on the
heavy side: no fuel relief, LE/TE skins counted as structure).  All stresses stay
below the 7075-T6 yield (503 MPa).

![Deformed shape at true scale](../img/takeoff_fig1_deformed_3d.png)

![Deflection and elastic twist](../img/takeoff_fig2_deflection_twist.png)

The swept wing washes out (nose-down elastic twist towards the tip) as it
bends up, as expected.

![Skin von Mises maps](../img/takeoff_fig3_skin_stress_maps.png)

The lower cover is more loaded than the upper one: with 6 % camber the upper
box skin is longer, so the neutral axis moves up.

![Peak stress per bay](../img/takeoff_fig4_peak_stress_per_bay.png)

## Limitations

* Linear static only; no buckling of the compressed upper cover (SOL 105 is
  the natural next step) and no geometric non-linearity.
* Simplified aerodynamics (no VSPAERO / panel loads yet), no fuel, engine or
  landing-gear masses, no flap / slat loads.
* The LE / TE skins carry bending strain (they are continuous with the box);
  in a real wing they are partly non-structural fairings.
* Stringers are CBARs on the skin nodes (no eccentricity offset); run-out
  stringers keep a negligible area instead of being removed.
