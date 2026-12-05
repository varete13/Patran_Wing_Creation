# Architecture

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
├── mkdocs.yml                     # Documentation site config
├── docs/                          # Documentation site (Markdown pages)
│   └── img/                       # Figures (generated)
├── legacy/                        # Original monolithic script and prototypes
└── tests/                         # pytest suite
```
