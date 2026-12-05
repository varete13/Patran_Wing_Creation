# Property zones

A **property zone** is a sub-group of one main group (`rib`, `spar`, `skin`,
`stringer`) with its own properties, so the same group can vary its
thickness, material or bar section along the wing.  Zones live in
`FEAProperties.zones`, are saved in the JSON and apply to both outputs:

* **BDF** — zone *k* (0-based) gets PID `101 + k`, and MID `101 + k` if it
  overrides the material; its elements carry the tag `zone`;
* **SES** — a Patran group `Zona_<name>` with the zone's surfaces / lines.

```python
fea = FEAProperties(zones=[
    {"name": "skin_root",  "component": "skin", "where": {"bay": {"max": 2}}, "t": 0.005},
    {"name": "box_top_0",  "component": "skin",
     "where": {"bay": 0, "section": "Box", "surface": "upper"}, "t": 0.007, "E": 72e9},
    {"name": "box_ribs",   "component": "rib", "where": {"section": "Box"}, "t": 0.004},
    {"name": "front_spar", "component": "spar", "where": {"spar": 0}, "t": 0.006},
    {"name": "str_root",   "component": "stringer", "where": {"bay": [0, 1]}, "A": 2e-4},
])
wing = Wing(..., fea_properties=fea)
```

## Selectors

Each `where` entry is a tag and a criterion: a scalar (equality), a list (any
of) or `{"min": …, "max": …}` (inclusive, either bound optional).

| Component | Selector tags | Overridable |
|-----------|---------------|-------------|
| `rib` | `rib`, `section`, `sub` | `t`, `E`, `nu`, `rho` |
| `spar` | `bay`, `spar` | `t`, `E`, `nu`, `rho` |
| `skin` | `bay`, `segment`, `surface`, `section` | `t`, `E`, `nu`, `rho` |
| `stringer` | `bay`, `stringer` | `A`, `I1`, `I2`, `J`, `E`, `nu`, `rho` |

Mesh-only tags (`layer`, `span_div`) are not allowed, so the zones in the SES
and in the BDF select exactly the same structure.

## Rules

* Unset fields inherit the component's base values.
* When zones overlap, the **last one wins** (each entity belongs to one zone).
* A zone that matches nothing raises a warning when the FE model is built.
