# Exports (SES / BDF)

```python
from perfilador import save_ses, save_bdf, build_fe_model, write_bdf, FEAProperties

save_ses(wing, "output.ses.01")                      # Patran session file (geometry)

model = save_bdf(wing, "output.bdf", FEAProperties(), # Nastran BDF (mesh)
                 n_rib_layers=2, n_span_div=2)

# or in two steps, keeping the neutral model
model = build_fe_model(wing, FEAProperties(), n_rib_layers=2, n_span_div=2)
write_bdf(model, "output.bdf")
```

![Close-up of the FE mesh at the wing root](../img/wing_fem_root.png)

Every node and element of the `FEModel` carries semantic tags, so loads,
property changes or results can be mapped back to the structure:

```python
model.select(component="skin", bay=0)               # skin panels of the first bay
model.select(component="rib", rib=3, section="Box") # rib 3, spar-box face
model.select(component="spar", spar=1)              # rear-spar webs
model.element_counts()   # {'CQUAD4:rib': …, 'CQUAD4:skin': …, 'CBAR:stringer': …}
```

Selector values can be a scalar, a list (any of) or a `{"min": …, "max": …}`
range: `model.select(component="skin", bay={"max": 2}, section=["LE", "Box"])`.

| Component | Element | PID | Tags |
|-----------|---------|-----|------|
| `rib` | CQUAD4 | 1 | `rib`, `y`, `section`, `sub`, `layer` |
| `spar` | CQUAD4 | 2 | `bay`, `y`, `spar`, `span_div` |
| `skin` | CQUAD4 | 3 | `bay`, `y`, `span_div`, `segment`, `surface` (upper/lower), `section` |
| `stringer` | CBAR | 4 | `bay`, `y`, `stringer`, `section`, `span_div` |

`y` is the spanwise position in metres: the rib station for rib elements and
the bay mid-span for spar, skin and stringer elements.

The SES file writes four Patran groups:

| Group name | Contents |
|------------|----------|
| `Secciones_Ala` | Rib trimmed surfaces |
| `Tramos_Largueros` | Spar lines and panels |
| `Tramos_Largerillos` | Stringer lines |
| `Secciones_Piel` | Skin quad-panel surfaces |
| `Zona_<name>` | One per [property zone](zones.md) |
