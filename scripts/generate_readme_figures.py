"""Regenerate the README figures in docs/img/.

2-D figures use matplotlib (core dependency).  The 3-D renders of the FE
model and the rotating GIF use PyVista, installed with the ``docs`` extra::

    pip install -e .[docs]
    python scripts/generate_readme_figures.py            # all figures
    python scripts/generate_readme_figures.py --no-3d    # matplotlib only

On a headless Linux box run it under a virtual display
(``xvfb-run -a python scripts/generate_readme_figures.py``).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from perfilador import FEAProperties, NACAAirfoil, Wing, plot_rib  # noqa: E402
from perfilador.fem.builder import build_fe_model  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
DEMO = "wing_cuts_hollow_var"

COLORS = {
    "rib": "#d95f02",
    "spar": "#1b9e77",
    "skin": "#7570b3",
    "stringer": "#e7298a",
}


# ----------------------------------------------------------------------
# 2-D figures (matplotlib)
# ----------------------------------------------------------------------


def planform(wing: Wing, path: Path) -> None:
    """Top view (planform) and front view (dihedral) of the wing."""
    fig, (ax_top, ax_front) = plt.subplots(
        2, 1, figsize=(10, 6.5), gridspec_kw={"height_ratios": [3, 1.2]}
    )
    ribs = wing.ribs
    y = np.array([r.span_position for r in ribs])

    # Planform: chordwise extent of each rib vs span
    le = np.array([r.profile[0].min() for r in ribs])
    te = np.array([r.profile[0].max() for r in ribs])
    ax_top.fill_between(y, le, te, color=COLORS["skin"], alpha=0.12)
    ax_top.plot(y, le, color="black", lw=1.5, label="LE / TE")
    ax_top.plot(y, te, color="black", lw=1.5)
    for i in range(len(wing.spar_positions)):
        xs = [r.spar_vertices[0][i] for r in ribs]
        ax_top.plot(y, xs, color=COLORS["spar"], lw=2.5,
                    label="Spars" if i == 0 else None)
    for k, r in enumerate(ribs):
        ax_top.plot([r.span_position] * 2, [le[k], te[k]], color=COLORS["rib"],
                    lw=1.2, label="Ribs" if k == 0 else None)
    ax_top.set_ylabel("x (chordwise) [m]")
    ax_top.invert_yaxis()
    ax_top.set_aspect("equal")
    ax_top.set_title("Planform (top view)")
    ax_top.legend(loc="upper right", frameon=False, fontsize=9)

    # Front view: every rib profile drawn at its span station
    for r in ribs:
        z = r.profile[1]
        ax_front.plot([r.span_position] * 2, [z.min(), z.max()],
                      color=COLORS["rib"], lw=2)
    zc = [0.5 * (r.profile[1].min() + r.profile[1].max()) for r in ribs]
    ax_front.plot(y, zc, color="black", lw=1, ls="--", label="Mean line (dihedral)")
    ax_front.set_xlabel("y (span) [m]")
    ax_front.set_ylabel("z [m]")
    ax_front.set_aspect("equal")
    ax_front.set_title("Front view")
    ax_front.legend(loc="upper left", frameon=False, fontsize=9)

    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def rib_section(path: Path) -> None:
    """Root rib: plain hollow sections vs. hollow inner-cut sub-sections."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 4.4), layout="constrained")
    for ax, demo, title in zip(
        axes,
        ["wing_hollow_var", DEMO],
        ["wall_thickness: hollow LE / spar box / TE",
         "inner_cuts + cut_wall_thickness: hollow sub-sections"],
    ):
        plot_rib(Wing.from_demos(demo).ribs[0], ax)
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def section_map(path: Path) -> None:
    """Local profile indices per section (helper for ``inner_cuts``)."""
    fig = Wing.section_map_plot(
        airfoil=NACAAirfoil("6412"),
        spar_positions=[0.2, 0.65],
        stringer_positions=np.linspace(0.05, 0.8, 8),
        n_skin_points=25,
        point_spacing="cosine",
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------
# 3-D figures (PyVista)
# ----------------------------------------------------------------------


def _component_grids(model):
    import pyvista as pv

    nodes = list(model.iter_nodes())
    index = {n.id: i for i, n in enumerate(nodes)}
    points = np.array([n.xyz for n in nodes])
    cell_type = {2: pv.CellType.LINE, 3: pv.CellType.TRIANGLE, 4: pv.CellType.QUAD}

    def grid(component, **tags):
        els = [
            e for e in model.iter_elements()
            if e.tags.get("component") == component
            and all(e.tags.get(k) == v for k, v in tags.items())
        ]
        if not els:
            return None
        cells, types = [], []
        for e in els:
            cells += [len(e.nodes), *(index[n] for n in e.nodes)]
            types.append(cell_type[len(e.nodes)])
        return pv.UnstructuredGrid(np.array(cells), np.array(types), points)

    return grid


def renders_3d(wing: Wing, out: Path) -> None:
    import pyvista as pv

    model = build_fe_model(wing, FEAProperties(), n_rib_layers=2, n_span_div=2)
    grid = _component_grids(model)

    def scene(size):
        pl = pv.Plotter(window_size=size, off_screen=True)
        pl.set_background("white")
        pl.add_mesh(grid("rib"), color=COLORS["rib"], show_edges=True,
                    edge_color="#5a2a00", line_width=0.5)
        pl.add_mesh(grid("spar"), color=COLORS["spar"], show_edges=True,
                    edge_color="#0b4d3a", line_width=0.5)
        pl.add_mesh(grid("skin", surface="lower"), color=COLORS["skin"],
                    opacity=0.35, show_edges=True, edge_color="#3d3a66",
                    line_width=0.3)
        stringers = grid("stringer")
        if stringers is not None:
            pl.add_mesh(stringers, color=COLORS["stringer"],
                        line_width=3 if size[0] > 1000 else 1.2)
        pl.add_legend(
            [["Ribs (CQUAD4)", COLORS["rib"]],
             ["Spars (CQUAD4)", COLORS["spar"]],
             ["Lower skin (CQUAD4)", COLORS["skin"]],
             ["Stringers (CBAR)", COLORS["stringer"]]],
            bcolor="white", face="r", size=(0.22, 0.18),
        )
        pl.enable_anti_aliasing("ssaa")
        return pl

    # FE model coordinates: x chordwise, y thickness, z span.
    overview = [(-22, 14, -16), (7, 0.5, 17), (0, 1, 0)]
    closeup = [(-7, 6, -6), (4.5, 0.5, 5), (0, 1, 0)]

    pl = scene((1400, 800))
    pl.camera_position = overview
    pl.render()
    pl.screenshot(str(out / "wing_fem.png"))
    pl.camera_position = closeup
    pl.render()
    pl.screenshot(str(out / "wing_fem_root.png"))
    pl.close()

    # Slow orbit GIF: small window, 4 deg/frame at 8 fps (32 deg/s, ~11 s per turn).
    # The camera orbits about the thickness axis from 35 deg above the wing
    # plane, so the wing is never seen edge-on.
    pl = scene((480, 300))
    pl.remove_legend()
    focal = np.array([7.5, 1.0, 17.5])
    radius, elev = 66.0, np.deg2rad(35)
    frames = []
    for k in range(90):
        az = np.deg2rad(-140 + 4 * k)
        offset = radius * np.array([np.cos(elev) * np.cos(az), np.sin(elev),
                                    np.cos(elev) * np.sin(az)])
        pl.camera_position = [tuple(focal + offset), tuple(focal), (0, 1, 0)]
        pl.render()
        frames.append(pl.screenshot(return_img=True))
    pl.close()
    _save_gif(frames, out / "wing_orbit.gif", fps=8)


def _save_gif(frames, path: Path, fps: int) -> None:
    """Write a compact GIF: one shared 32-colour palette, optimised frames."""
    from PIL import Image

    imgs = [Image.fromarray(f) for f in frames]
    palette = imgs[0].quantize(colors=32, method=Image.Quantize.MEDIANCUT)
    imgs = [im.quantize(palette=palette, dither=Image.Dither.NONE) for im in imgs]
    imgs[0].save(path, save_all=True, append_images=imgs[1:], loop=0,
                 duration=int(1000 / fps), optimize=True, disposal=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-3d", action="store_true", help="skip the PyVista renders")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    wing = Wing.from_demos(DEMO)
    planform(wing, OUT / "planform.png")
    rib_section(OUT / "rib_section.png")
    section_map(OUT / "section_map.png")
    if not args.no_3d:
        renders_3d(wing, OUT)
    for f in sorted(OUT.iterdir()):
        print(f"{f.relative_to(OUT.parents[1])}  {f.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
