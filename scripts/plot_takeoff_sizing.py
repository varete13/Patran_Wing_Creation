"""True-scale drawings of the take-off pre-design of ``wing_const``.

Usage::

    python scripts/plot_takeoff_sizing.py OUT_DIR

Writes ``sizing_sections.png`` (rib sections at true scale with the real
skin / web thicknesses and Z-stringers, plus a detail) and
``sizing_planform.png`` (upper-skin thickness on the planform and the
spanwise sizing).  The sizing is the one of ``scripts/takeoff_sol101.py``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

import takeoff_sol101 as T  # noqa: E402
from perfilador import build_fe_model  # noqa: E402

# Validated reference palette (dataviz skill)
C_BOX, C_LETE, C_SPAR, C_STR = "#257de0", "#00b894", "#f47230", "#191919"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


def _clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=TEXT2, labelsize=8)


class SizingPlot:
    def __init__(self) -> None:
        self.wing = T.build_wing()
        self.model = build_fe_model(self.wing, n_rib_layers=2, n_span_div=4)
        self.xyz = {nid: n.xyz for nid, n in self.model.nodes.items()}

    def prop(self, e):
        return self.model.properties[e.pid]

    # ------------------------------------------------------------------
    def section_parts(self, bay: int):
        """Skin bands, spar bands and Z-stringers at the inboard rib of *bay*."""
        wing, model, xyz = self.wing, self.model, self.xyz
        rib = wing.ribs[bay]
        z0 = rib.span_position
        on_rib = lambda n: abs(xyz[n][2] - z0) < 1e-9  # noqa: E731
        px, py = rib.unique_profile()
        nu = len(px)
        cen = np.array([px.mean(), py.mean()])
        skins, spars, strs = [], [], []
        for e in model.select(component="skin", bay=bay, span_div=0):
            a, b = [xyz[n][:2] for n in e.nodes if on_rib(n)]
            t = self.prop(e).t
            d = b - a
            nrm = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            if np.dot(cen - 0.5 * (a + b), nrm) < 0:
                nrm = -nrm
            skins.append(([a, b, b + t * nrm, a + t * nrm], e.tags["section"] == "Box", t))
        for e in model.select(component="spar", bay=bay, span_div=0):
            a, b = [xyz[n][:2] for n in e.nodes if on_rib(n)]
            t = self.prop(e).t
            d = (b - a) / np.linalg.norm(b - a)
            nrm = np.array([-d[1], d[0]]) * t / 2
            spars.append(([a + nrm, b + nrm, b - nrm, a - nrm], t))
        for e in model.select(component="stringer", bay=bay, span_div=0):
            area = self.prop(e).A
            if area < 1e-5:  # run-out stringer
                continue
            n0 = [n for n in e.nodes if on_rib(n)][0]
            p = xyz[n0][:2]
            j = n0 - rib.ids.point_start
            tang = np.array([px[(j + 1) % nu] - px[j - 1], py[(j + 1) % nu] - py[j - 1]])
            tang /= np.linalg.norm(tang)
            inward = np.array([-tang[1], tang[0]])
            if np.dot(cen - p, inward) < 0:
                inward = -inward
            t_skin = max(t for poly, _, t in skins
                         if np.allclose(poly[0], p) or np.allclose(poly[1], p))
            strs.append((p + inward * t_skin, inward, tang, area))
        return skins, spars, strs

    def draw_section(self, ax, bay: int, x0: float, y0: float):
        skins, spars, strs = self.section_parts(bay)
        for poly, box, _ in skins:
            ax.add_patch(Polygon(np.array(poly) - [x0, y0], closed=True, lw=0,
                                 fc=C_BOX if box else C_LETE))
        for poly, _ in spars:
            ax.add_patch(Polygon(np.array(poly) - [x0, y0], closed=True, lw=0, fc=C_SPAR))
        for base, n, tg, area in strs:
            z = T.z_stringer(area)
            h, b, t = z["h"], z["b"], z["t"]
            o = base - [x0, y0]

            def rect(p0, u, lu, v, lv):
                return Polygon([p0, p0 + u * lu, p0 + u * lu + v * lv, p0 + v * lv],
                               lw=0, fc=C_STR)

            ax.add_patch(rect(o - tg * t / 2, n, h, tg, t))                 # web
            ax.add_patch(rect(o - tg * t / 2, tg, b, n, t))                 # skin flange
            ax.add_patch(rect(o + n * (h - t) + tg * t / 2, -tg, b, n, t))  # free flange
        return skins, spars, strs

    # ------------------------------------------------------------------
    def sections_figure(self, path: Path) -> None:
        wing, xyz = self.wing, self.xyz
        fig = plt.figure(figsize=(12, 9.6))
        gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1.4], hspace=0.6)
        width = 9.6  # same horizontal extent on every axis → same scale
        root_ax = None
        for row, bay in enumerate([0, 4, 8]):
            ax = fig.add_subplot(gs[row])
            px, py = wing.ribs[bay].unique_profile()
            x0, y0 = px.min(), py.min()
            skins, spars, strs = self.draw_section(ax, bay, x0, y0)
            t_box = max(t for _, b, t in skins if b) * 1e3
            t_lete = max(t for _, b, t in skins if not b) * 1e3
            t_web = max(t for _, t in spars) * 1e3
            a_str = max(a for *_, a in strs) * 1e4
            ax.set_xlim(-0.2, width - 0.2)
            ax.set_ylim(-0.2, 1.35)
            ax.set_aspect("equal")
            y = wing.ribs[bay].span_position
            ax.set_title(
                f"Rib {bay}  (y = {y:.1f} m, chord {float(wing.chord_at(y)):.2f} m) — "
                f"box skin {t_box:.0f} mm · LE/TE {t_lete:.1f} mm · web {t_web:.0f} mm · "
                f"{len(strs) // 2} stringers/cover × {a_str:.0f} cm²", loc="left", fontsize=10)
            ax.set_ylabel("m")
            _clean(ax)
            if row == 0:
                root_ax = ax
        axz = fig.add_subplot(gs[3])
        px, py = wing.ribs[0].unique_profile()
        x0, y0 = px.min(), py.min()
        self.draw_section(axz, 0, x0, y0)
        fs = xyz[wing.ribs[0].spar_ids[0]][:2] - [x0, y0]
        win = (fs[0] - 0.25, fs[0] + 0.95, fs[1] - 0.22, fs[1] + 0.14)
        axz.set_xlim(win[0], win[1])
        axz.set_ylim(win[2], win[3])
        axz.set_aspect("equal")
        axz.set_title("Detail of rib 0: front spar / upper box cover "
                      "(true proportions, 1.2 m wide window)", loc="left", fontsize=10)
        axz.set_xlabel("chord x [m]")
        _clean(axz)
        root_ax.add_patch(Rectangle((win[0], win[2]), win[1] - win[0], win[3] - win[2],
                                    fill=False, ec=TEXT2, lw=0.8, ls="--"))
        handles = [Rectangle((0, 0), 1, 1, fc=c) for c in (C_BOX, C_LETE, C_SPAR, C_STR)]
        fig.legend(handles, ["Box skin", "LE / TE skin", "Spar web", "Z-stringer"],
                   loc="upper left", bbox_to_anchor=(0.005, 0.965), ncol=4,
                   frameon=False, fontsize=9)
        fig.suptitle("wing_const take-off pre-design — sections at true scale "
                     "(no thickness exaggeration)", x=0.01, ha="left", y=0.995)
        fig.savefig(path, dpi=170, bbox_inches="tight")
        plt.close(fig)

    # ------------------------------------------------------------------
    def planform_figure(self, path: Path) -> None:
        wing, model, xyz = self.wing, self.model, self.xyz
        cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
        fig = plt.figure(figsize=(12, 8))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.35, wspace=0.22)
        ax = fig.add_subplot(gs[0, :])
        up = model.select(component="skin", surface="upper")
        polys = [[(xyz[n][2], xyz[n][0]) for n in e.nodes] for e in up]
        tv = np.array([self.prop(e).t * 1e3 for e in up])
        pc = PolyCollection(polys, array=tv, cmap=cmap, norm=Normalize(0, tv.max()),
                            edgecolors="none")
        ax.add_collection(pc)
        # active stringers of the upper cover (run-outs stop)
        for e in model.select(component="stringer"):
            if self.prop(e).A < 1e-5 or e.tags["stringer"] >= T.STRINGERS_PER_COVER:
                continue
            a, b = (xyz[n] for n in e.nodes)
            ax.plot([a[2], b[2]], [a[0], b[0]], color="white", lw=0.35, alpha=0.8)
        for rib in wing.ribs:
            xs = [xyz[n][0] for n in (rib.ids.point_start, rib.ids.point_start + rib.n_skin_points - 1)]
            ax.plot([rib.span_position] * 2, xs, color="white", lw=0.9)
        zs = [r.span_position for r in wing.ribs]
        for k, lbl in ((0, "front spar"), (1, "rear spar")):
            xs = [xyz[r.spar_ids[k]][0] for r in wing.ribs]
            ax.plot(zs, xs, color=C_SPAR, lw=1.6)
            ax.annotate(lbl, (zs[-1], xs[-1]), xytext=(5, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
        ax.autoscale_view()
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_xlabel("span z [m]")
        ax.set_ylabel("chord x [m]")
        ax.set_title("Upper skin thickness, planform at true scale "
                     "(white: ribs and stringers)", loc="left")
        _clean(ax)
        fig.colorbar(pc, ax=ax, shrink=0.85, label="skin thickness [mm]")

        ys = zs
        step_y = [v for a, b in zip(ys, ys[1:]) for v in (a, b)]

        def per_bay(fn):
            return [v for b in range(len(ys) - 1) for v in (fn(b),) * 2]

        a1 = fig.add_subplot(gs[1, 0])
        series = [
            ("Box skin", lambda b: self.prop(model.select(component="skin", bay=b, section="Box")[0]).t * 1e3, C_BOX),
            ("Spar web", lambda b: self.prop(model.select(component="spar", bay=b)[0]).t * 1e3, C_SPAR),
            ("LE / TE skin", lambda b: self.prop(model.select(component="skin", bay=b, section="LE")[0]).t * 1e3, C_LETE),
        ]
        for name, fn, c in series:
            v = per_bay(fn)
            a1.plot(step_y, v, color=c, lw=2, label=name)
            a1.annotate(f"{v[0]:.0f} mm" if v[0] >= 10 else f"{v[0]:.1f} mm", (0, v[0]),
                        xytext=(4, 6), textcoords="offset points", fontsize=8, color=TEXT)
        a1.set_title("Thickness per bay", loc="left")
        a1.set_ylabel("thickness [mm]")
        a1.legend(frameon=False, fontsize=9)

        a2 = fig.add_subplot(gs[1, 1])
        v = per_bay(lambda b: max(self.prop(e).A for e in model.select(component="stringer", bay=b)) * 1e4)
        a2.plot(step_y, v, color=C_STR, lw=2)
        a2.annotate(f"{v[0]:.1f} cm²", (0, v[0]), xytext=(4, -12), textcoords="offset points",
                    fontsize=8, color=TEXT)
        y_ro = next((ys[b] for b in range(len(ys) - 1)
                     if min(self.prop(e).A for e in model.select(component="stringer", bay=b)) < 1e-5),
                    None)
        if y_ro is not None:
            a2.axvline(y_ro, color=TEXT2, lw=1, ls="--")
            a2.text(y_ro, max(v) * 0.95, f"  every other stringer\n  runs out (y = {y_ro:.1f} m)",
                    fontsize=8, color=TEXT2, va="top")
        a2.set_title(f"Z-stringer area ({T.STRINGERS_PER_COVER} per cover, box only)", loc="left")
        a2.set_ylabel("area [cm²]")
        for a in (a1, a2):
            a.set_xlabel("span z [m]")
            a.grid(color=GRID, lw=0.6)
            a.set_axisbelow(True)
            a.set_ylim(bottom=0)
            _clean(a)
            for s in ("left", "bottom"):
                a.spines[s].set_color(GRID)
        fig.savefig(path, dpi=170, bbox_inches="tight")
        plt.close(fig)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else "out_takeoff")
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "axes.titlecolor": TEXT, "axes.titlesize": 11})
    sp = SizingPlot()
    sp.sections_figure(out / "sizing_sections.png")
    sp.planform_figure(out / "sizing_planform.png")
    print(out / "sizing_sections.png")
    print(out / "sizing_planform.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
