# Getting started

## Requirements

| Package | Purpose |
|---------|---------|
| `numpy` | Array maths |
| `scipy` | Spanwise interpolation (`interp1d`) and cross-section integrals |
| `matplotlib` | Visualisation |
| `shapely` | Polygon offset for hollow ribs |
| `pyNastran` *(dev)* | Reading BDF files back in the test suite |
| `pytest` *(dev)* | Test suite |
| `pyvista` *(docs)* | 3-D renders of the FE model for the documentation figures |
| `mkdocs-material` *(docs)* | Builds this documentation site |

Install (editable, with test dependencies):

```bash
pip install -e .[dev]
# optional, only for scripts/run_ses_in_patran.py
pip install -e .[patran-gui]
```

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

## Running the examples

```bash
python scripts/generate_configs.py   # refresh configs/wing_demos.json
python main.py                       # plots + SES/BDF exports
python -m pytest                     # test suite

pip install -e .[docs]
python scripts/generate_readme_figures.py   # rebuild docs/img/ (xvfb-run -a … when headless)
mkdocs serve                                # preview the docs at http://127.0.0.1:8000
```

`main.py` loads the demo wings (constant profile, variable profile, cosine spacing, hollow ribs, inner cuts, combined) from `configs/wing_demos.json` and exports a `.ses.01` file for each, plus a BDF example.
