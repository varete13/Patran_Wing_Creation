# Patran Wing Creation

[![Docs](https://github.com/varete13/Patran_Wing_Creation/actions/workflows/docs.yml/badge.svg)](https://varete13.github.io/Patran_Wing_Creation/)

Parametric NACA 4-digit wing geometry generator for Nastran/Patran FEA.
Generates rib profiles, spar and stringer geometry, and exports to **Patran SES session files** (`.ses`) or **Nastran BDF** (`.bdf`).

<p align="center">
  <img src="docs/img/wing_fem.png" alt="FE model of a tapered wing with hollow ribs, spars, lower skin and stringers" width="80%">
</p>

## Documentation

**📖 https://varete13.github.io/Patran_Wing_Creation/**

| Page | What it covers |
|------|----------------|
| [Getting started](https://varete13.github.io/Patran_Wing_Creation/getting-started/) | Install, quick start, running the examples |
| [Wing geometry](https://varete13.github.io/Patran_Wing_Creation/guide/wing-geometry/) | `WingConfig` parameters, variable airfoil, entity budget |
| [Hollow ribs & inner cuts](https://varete13.github.io/Patran_Wing_Creation/guide/ribs/) | Wall thickness per section, profile index convention, cuts |
| [Exports (SES / BDF)](https://varete13.github.io/Patran_Wing_Creation/guide/exports/) | Patran session files, Nastran mesh, tags, groups |
| [Nastran ID scheme](https://varete13.github.io/Patran_Wing_Creation/guide/ids/) | How grid, surface and element IDs are allocated |
| [JSON & logging](https://varete13.github.io/Patran_Wing_Creation/guide/serialisation/) | Saving/loading wings, `schema_version`, debug output |
| [Architecture](https://varete13.github.io/Patran_Wing_Creation/architecture/) | Package layout, data flow and how to extend it |

The pages are Markdown files in [`docs/`](docs/), so they also read fine on GitHub.

## Quick start

```bash
pip install -e .[dev]
python main.py          # demo wings: plots + SES/BDF exports
python -m pytest        # test suite
```

```python
from perfilador import Wing, save_ses, save_bdf, FEAProperties

wing = Wing.from_demos("wing_hollow")              # or Wing.from_json("my_wing.json")
save_ses(wing, "my_wing.ses.01")                 # Patran geometry
save_bdf(wing, "my_wing.bdf", FEAProperties())   # Nastran mesh
```

## Working on the docs

```bash
pip install -e .[docs]
mkdocs serve            # live preview at http://127.0.0.1:8000
```

Every push to `main` that touches `docs/` or `mkdocs.yml` rebuilds and publishes the site
(`.github/workflows/docs.yml`).
