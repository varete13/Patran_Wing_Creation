"""Simplified take-off static analysis (SOL 101) of the ``wing_const`` demo.

The demo is airliner-sized (35 m semi-span, 9 → 2 m chord, ~350 m² for the
two wings), so the case is set up for an aircraft of that class:

* MTOW 230 t (wing loading ≈ 650 kg/m²);
* subcase 1 — lift-off / initial climb, n = 1.2;
* subcase 2 — flaps-extended manoeuvre limit, n = 2.0 (CS 25.345);
* elliptic spanwise lift, triangular chordwise (centre of pressure at c/3),
  65 % on the upper skin / 35 % on the lower skin;
* inertia relief of the wing structure only (no fuel, engine or landing gear
  masses: conservative for root bending);
* root rib clamped.

Sizing is a quick "fully stressed" pre-design for the n = 2.5 manoeuvre
(CS 25.337), not for the take-off cases themselves: box covers from the
elliptic-lift bending moment at 300 MPa (70 % skin / 30 % stringers), spar
webs from the shear at 150 MPa, minimum gauges elsewhere.  The thicknesses
are applied per bay / rib through property zones selected by ``y``.

Stringering is made realistic on top of the demo geometry: 18 Z-stringers
per cover, only inside the wing box, placed exactly on profile nodes
(``exact_structure_stations``); every other stringer runs out where the
pitch would drop below 12 cm.

Usage::

    python scripts/takeoff_sol101.py [--out DIR] [--solver mystran|nastran] [--exe PATH]

MYSTRAN is found through ``MYSTRAN_EXE`` or the ``PATH``.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from perfilador import FEAProperties, Wing, build_fe_model  # noqa: E402
from perfilador.analysis import (  # noqa: E402
    G0,
    LoadCase,
    SpanwiseLift,
    StaticAnalysis,
    read_static_results,
    run_solver,
    structural_mass,
    write_sol101,
)
from perfilador.fea_props import BarProps, MatProps  # noqa: E402

MTOW = 230_000.0          # kg
CASES = [("Lift-off / climb n=1.2", 1.2), ("Flaps-extended manoeuvre n=2.0", 2.0)]

# Aluminium 7075-T6 (skins, stringers, spars) and 2024-T3 (ribs)
AL7075 = dict(E=71.7e9, nu=0.33, rho=2810.0)
AL2024 = dict(E=73.1e9, nu=0.33, rho=2780.0)

N_DESIGN = 2.5            # sizing manoeuvre (CS 25.337)
SIGMA_COVER = 300e6       # Pa, box-cover allowable at N_DESIGN
TAU_WEB = 150e6           # Pa, spar-web shear allowable at N_DESIGN
SKIN_SHARE = 0.7          # cover area in the skin (rest in the stringers)
MIN_SKIN, MIN_WEB, MIN_STR_A = 0.004, 0.004, 2.0e-4
LE_TE_SKIN = (0.003, 0.002)   # m, root → tip
RIB_T = (0.005, 0.003)        # m, root → tip (tip rib: root value)

# Stringers: only in the wing box (slats / flaps carry none), evenly pitched;
# every other one runs out where the pitch would drop below RUNOUT_PITCH.
STRINGERS_PER_COVER = 18
RUNOUT_PITCH = 0.12           # m
RUNOUT_AREA = 1.0e-6          # m², area left on a run-out stringer (≈ none)


def _lerp(pair, y, span):
    a, b = pair
    return a + (b - a) * y / span


def z_stringer(area: float) -> dict:
    """Z-stringer of cross-section *area* with realistic proportions.

    Height ``h = 2.5·√A``, flanges ``b = 0.45·h``, constant thickness
    ``t = A / (h + 2b)``.  Returns the geometry and the CBAR properties
    with the orientation vector along the chord (element y = chordwise):
    ``I2`` is the out-of-skin-plane bending inertia, ``I1`` the in-plane one.
    """
    h = 2.5 * np.sqrt(area)
    b = 0.45 * h
    t = area / (h + 2 * b)
    # about the centroid axis parallel to the skin (Z is point-symmetric)
    i_out = t * h**3 / 12 + 2 * (b * t**3 / 12 + b * t * (h / 2 - t / 2) ** 2)
    # about the axis normal to the skin
    i_in = h * t**3 / 12 + 2 * (t * b**3 / 12 + b * t * (b / 2) ** 2)
    j = (h + 2 * b) * t**3 / 3
    return {"h": h, "b": b, "t": t, "A": area, "I1": i_in, "I2": i_out, "J": j}


def stringer_layout(spar_positions) -> list[float]:
    xf, xr = spar_positions[0], spar_positions[-1]
    n = STRINGERS_PER_COVER
    return [xf + (xr - xf) * (i + 1) / (n + 1) for i in range(n)]


def runout_stringers(n: int) -> list[int]:
    """Stringer tags of the run-out positions (odd position index), upper
    tags ``i`` and lower tags ``2n − 1 − i``."""
    odd = [i for i in range(n) if i % 2 == 1]
    return odd + [2 * n - 1 - i for i in odd]


def design_loads(span: float, total_lift: float, s: np.ndarray):
    """Shear V(s) and bending moment M(s) of an elliptic lift on [0, span]."""
    eta = np.linspace(0.0, span, 2001)
    lp = 4 * total_lift / (np.pi * span) * np.sqrt(np.clip(1 - (eta / span) ** 2, 0, None))
    V = np.array([np.trapezoid(lp[eta >= si], eta[eta >= si]) for si in s])
    M = np.array([np.trapezoid(lp[eta >= si] * (eta[eta >= si] - si), eta[eta >= si]) for si in s])
    return V, M


def _box_geometry(wing: Wing, y: float) -> tuple[float, float, float]:
    """(box width, effective cover lever arm, mean spar height) at *y* [m]."""
    c = float(wing.chord_at(y))
    xf, xr = wing.spar_positions[0], wing.spar_positions[-1]
    x = np.linspace(xf, xr, 21)
    _, yu, _, yl = wing.airfoil_at(y).evaluate(x)
    depth = (yu - yl) * c
    return (xr - xf) * c, 0.9 * float(depth.mean()), float(0.5 * (depth[0] + depth[-1]))


def sizing_zones(wing: Wing) -> list[dict]:
    """Per-bay / per-rib property zones of the n = 2.5 pre-design."""
    span = wing.span
    ys = [r.span_position for r in wing.ribs]
    mids = np.array([0.5 * (a + b) for a, b in zip(ys, ys[1:])])
    # Size each bay for its inboard end (most loaded section of the bay)
    V, M = design_loads(span, N_DESIGN * MTOW * G0 / 2.0, np.array(ys[:-1]))
    n_str = STRINGERS_PER_COVER
    runout = runout_stringers(n_str)
    zones = []
    for k, (y0, y1) in enumerate(zip(ys, ys[1:])):
        sel = {"y": {"min": y0, "max": y1}}
        width, lever, h_spar = _box_geometry(wing, y0)
        ro = width / (n_str + 1) < RUNOUT_PITCH
        n_active = n_str - (len(runout) // 2 if ro else 0)
        t_eq = M[k] / (lever * width * SIGMA_COVER)
        t_skin = max(SKIN_SHARE * t_eq, MIN_SKIN)
        a_str = max((1 - SKIN_SHARE) * t_eq * width / n_active, MIN_STR_A)
        t_web = max(V[k] / (2 * h_spar * TAU_WEB), MIN_WEB)
        zs = z_stringer(a_str)
        zones += [
            {"name": f"skin_b{k}", "component": "skin", "where": sel,
             "t": _lerp(LE_TE_SKIN, mids[k], span)},
            {"name": f"box_b{k}", "component": "skin",
             "where": {**sel, "section": "Box"}, "t": round(t_skin, 5)},
            {"name": f"spar_b{k}", "component": "spar", "where": sel, "t": round(t_web, 5)},
            {"name": f"str_b{k}", "component": "stringer", "where": sel,
             **{p: zs[p] for p in ("A", "I1", "I2", "J")}},
        ]
        if ro:
            zr = z_stringer(RUNOUT_AREA)
            zones.append({"name": f"runout_b{k}", "component": "stringer",
                          "where": {**sel, "stringer": runout},
                          **{p: zr[p] for p in ("A", "I1", "I2", "J")}})
    for i, y in enumerate(ys):
        t = RIB_T[0] if i == len(ys) - 1 else _lerp(RIB_T, y, span)
        zones.append({"name": f"rib_{i}", "component": "rib", "where": {"rib": i}, "t": t})
    return zones


def build_wing() -> Wing:
    demos = json.loads((ROOT / "configs" / "wing_demos.json").read_text())
    base = Wing.from_dict(demos["wing_const"])
    # Realistic stringering: box-only stringers exactly on profile nodes
    cfg = dataclasses.replace(
        base.config,
        stringer_positions=stringer_layout(base.config.spar_positions),
        exact_structure_stations=True,
    )
    base = Wing(cfg)
    zmin = z_stringer(MIN_STR_A)
    fea = FEAProperties(
        rib=MatProps(t=RIB_T[0], **AL2024),
        spar=MatProps(t=MIN_WEB, **AL7075),
        skin=MatProps(t=LE_TE_SKIN[0], **AL7075),
        stringer=MatProps(**AL7075),
        stringer_bar=BarProps(**{p: zmin[p] for p in ("A", "I1", "I2", "J")}),
    )
    fea = dataclasses.replace(fea, zones=sizing_zones(base))
    return Wing(dataclasses.replace(cfg, fea_properties=fea))


def make_analysis() -> StaticAnalysis:
    cases = [
        LoadCase(name, lift=SpanwiseLift(total=n * MTOW * G0 / 2.0, chordwise="triangular"),
                 load_factor=n)
        for name, n in CASES
    ]
    return StaticAnalysis(cases, title="wing_const take-off SOL 101")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="out_takeoff")
    ap.add_argument("--solver", default="mystran")
    ap.add_argument("--exe", default=None)
    ap.add_argument("--n-span-div", type=int, default=4)
    ap.add_argument("--plots", action="store_true", help="write PNG figures")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wing = build_wing()
    model = build_fe_model(wing, n_rib_layers=2, n_span_div=args.n_span_div)
    analysis = make_analysis()
    deck = out / "wing_takeoff.bdf"
    write_sol101(model, wing, analysis, str(deck))
    print(f"deck: {deck}  ({len(model.nodes)} grids, {len(model.elements)} elements)")
    op2 = run_solver(deck, args.solver, args.exe)
    results = read_static_results(op2)
    summary = summarise(wing, model, analysis, results)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if args.plots:
        for f in plot_results(wing, model, analysis, results, out):
            print("figure:", f)
    return 0


def _mass_moment(model) -> float:
    """First moment of the structural mass about the root plane [kg·m]."""
    total = 0.0
    for e in model.elements.values():
        p = model.properties[e.pid]
        rho = model.materials[p.mid].rho
        pts = np.array([model.nodes[n].xyz for n in e.nodes])
        if e.type == "CQUAD4":
            m = rho * p.t * 0.5 * np.linalg.norm(np.cross(pts[2] - pts[0], pts[3] - pts[1]))
        else:
            m = rho * p.A * float(np.linalg.norm(pts[1] - pts[0]))
        total += m * float(pts[:, 2].mean())
    return total


def summarise(wing, model, analysis, results) -> dict:
    """Equilibrium, deflection and stress checks per subcase."""
    mass = structural_mass(model)
    span = wing.span
    tip_z = max(n.xyz[2] for n in model.nodes.values())
    mass_moment = _mass_moment(model)  # ∫ m(z)·z dz  [kg·m]
    tip_nodes = [nid for nid, n in model.nodes.items() if abs(n.xyz[2] - tip_z) < 1e-9]
    out = {"structural_mass_kg_half_wing": round(mass, 1), "cases": []}
    for k, lc in enumerate(analysis.load_cases, start=1):
        r = results[k]
        lift = lc.lift.total if lc.lift else 0.0
        applied_y = lift - lc.load_factor * lc.g * mass
        react = r.reaction_total()
        # Root bending moment from the reactions, about the chordwise x axis
        # through the root plane (z = 0): Mx = Σ (y·Fz − z·Fy) + Mx_i
        m_root = 0.0
        for nid, f in r.spc_forces.items():
            x, y, z = model.nodes[nid].xyz
            m_root += y * f[2] - z * f[1] + f[3]
        tip_uy = np.mean([r.displacements[n][1] for n in tip_nodes])
        skin_vm = [v for e, v in r.shell_von_mises.items()
                   if model.elements[e].tags["component"] == "skin"]
        spar_vm = [v for e, v in r.shell_von_mises.items()
                   if model.elements[e].tags["component"] == "spar"]
        rib_vm = [v for e, v in r.shell_von_mises.items()
                  if model.elements[e].tags["component"] == "rib"]
        # Expected root moment: elliptic lift L·4b/(3π) minus structure weight
        m_expected = lift * 4 * span / (3 * np.pi) - lc.load_factor * lc.g * mass_moment
        i_max = max(r.shell_von_mises, key=lambda e: r.shell_von_mises[e]
                    if model.elements[e].tags["component"] == "skin" else -1)
        out["cases"].append({
            "name": lc.name,
            "lift_N": round(lift),
            "net_vertical_load_N": round(applied_y),
            "reaction_sum_N": [round(float(v)) for v in react[:3]],
            "equilibrium_error": float(abs(react[1] + applied_y) / max(abs(applied_y), 1.0)),
            "root_moment_expected_Nm": round(m_expected),
            "root_moment_from_reactions_Nm": round(abs(m_root)),
            "skin_vm_max_at": {k: model.elements[i_max].tags[k]
                               for k in ("bay", "section", "surface")},
            "tip_deflection_m": round(float(tip_uy), 3),
            "tip_deflection_pct_span": round(float(100 * tip_uy / span), 2),
            "skin_vm_max_MPa": round(max(skin_vm) / 1e6, 1),
            "skin_vm_p95_MPa": round(float(np.percentile(skin_vm, 95)) / 1e6, 1),
            "spar_vm_max_MPa": round(max(spar_vm) / 1e6, 1),
            "rib_vm_max_MPa": round(max(rib_vm) / 1e6, 1),
            "stringer_axial_MPa": [round(min(r.bar_axial.values()) / 1e6, 1),
                                   round(max(r.bar_axial.values()) / 1e6, 1)],
        })
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# Validated reference palette (dataviz skill): categorical slots 1-2, blue ramp
CASE_COLORS = ["#257de0", "#f47230"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
YIELD_7075 = 503.0  # MPa


def _style(ax):
    ax.tick_params(colors=TEXT2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_results(wing, model, analysis, results, out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "axes.titlecolor": TEXT, "axes.titlesize": 11})
    cmap = LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)
    names = [lc.name for lc in analysis.load_cases]
    files: list[Path] = []
    skin = [e for e in model.elements.values() if e.tags["component"] == "skin"]
    xyz = {nid: n.xyz for nid, n in model.nodes.items()}

    # ---- 1. Deformed wing (true scale), skin von Mises, last case -------------
    k_last = len(analysis.load_cases)
    r = results[k_last]
    vm = np.array([r.shell_von_mises[e.id] / 1e6 for e in skin])
    norm = Normalize(0.0, float(np.percentile(vm, 99.5)))
    fig = plt.figure(figsize=(11, 6.2))
    ax = fig.add_subplot(projection="3d")
    und = [[xyz[n] for n in e.nodes] for e in skin if e.tags["surface"] == "upper"]
    ax.add_collection3d(Poly3DCollection(
        [[(p[2], p[0], p[1]) for p in q] for q in und],
        facecolors=(1, 1, 1, 0), edgecolors="#bdbdbd", linewidths=0.25))
    defd, cols = [], []
    for e, v in zip(skin, vm):
        if e.tags["surface"] != "upper":
            continue
        q = [xyz[n] + r.displacements[n][:3] for n in e.nodes]
        defd.append([(p[2], p[0], p[1]) for p in q])
        cols.append(cmap(norm(v)))
    ax.add_collection3d(Poly3DCollection(defd, facecolors=cols, edgecolors="none"))
    allp = np.array([p for q in defd + [[(p[2], p[0], p[1]) for p in q] for q in und] for p in q])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    pad = 0.04 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    ax.set_zlim(lo[2] - pad[2], hi[2] + pad[2])
    ax.set_box_aspect(tuple(hi - lo + 2 * pad))   # true scale on every axis
    ax.view_init(elev=12, azim=-70)
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.set_xlabel("span z [m]")
    ax.set_ylabel("chord x [m]")
    ax.set_zlabel("vertical y [m]")
    ax.set_title(f"{names[-1]} — deformed shape at true scale (grey: undeformed)\n"
                 "upper skin, von Mises stress", loc="left")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.14, label="von Mises [MPa]")
    f = out / "fig1_deformed_3d.png"
    fig.savefig(f, dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append(f)

    # ---- 2. Spanwise deflection and twist (small multiples) -------------------
    zs = sorted({round(float(n.xyz[2]), 6) for n in model.nodes.values()})
    by_z: dict[float, list[int]] = {}
    for nid, n in model.nodes.items():
        by_z.setdefault(round(float(n.xyz[2]), 6), []).append(nid)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, (name, col) in enumerate(zip(names, CASE_COLORS), start=1):
        res = results[k]
        uy = [np.mean([res.displacements[n][1] for n in by_z[z]]) for z in zs]
        a1.plot(zs, uy, color=col, lw=2, label=name)
        a1.annotate(f"{uy[-1]:.2f} m", (zs[-1], uy[-1]), xytext=(4, 0),
                    textcoords="offset points", va="center", color=TEXT, fontsize=9)
        tw = []
        for rib in wing.ribs:
            nf, nr = rib.spar_ids[0], rib.spar_ids[len(rib.spar_ids) // 2 - 1]
            dx = xyz[nr][0] - xyz[nf][0]
            tw.append(np.degrees(np.arctan2(res.displacements[nf][1] - res.displacements[nr][1], dx)))
        a2.plot([rb.span_position for rb in wing.ribs], tw, color=col, lw=2, marker="o",
                ms=5, label=name)
    a1.set_title("Vertical deflection (section mean)", loc="left")
    a1.set_xlabel("span z [m]")
    a1.set_ylabel("u_y [m]")
    a2.set_title("Elastic twist at the ribs (+ = nose up)", loc="left")
    a2.set_xlabel("span z [m]")
    a2.set_ylabel("twist [deg]")
    for a in (a1, a2):
        _style(a)
        a.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    f = out / "fig2_deflection_twist.png"
    fig.savefig(f, dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append(f)

    # ---- 3. Skin von Mises maps, upper / lower (last case) --------------------
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True)
    for ax, surface in zip(axes, ("upper", "lower")):
        els = [e for e in skin if e.tags["surface"] == surface]
        polys = [[(xyz[n][2], xyz[n][0]) for n in e.nodes] for e in els]
        vals = [r.shell_von_mises[e.id] / 1e6 for e in els]
        pc = PolyCollection(polys, array=np.array(vals), cmap=cmap, norm=norm,
                            edgecolors="white", linewidths=0.15)
        ax.add_collection(pc)
        for rib in wing.ribs:
            ax.axvline(rib.span_position, color="#9c9c9c", lw=0.5, ls=":")
        ax.autoscale_view()
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_ylabel("chord x [m]")
        ax.set_title(f"{surface.capitalize()} skin", loc="left")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT2, labelsize=9)
    axes[-1].set_xlabel("span z [m]   (dotted: ribs)")
    fig.suptitle(f"{names[-1]} — skin von Mises stress", x=0.01, ha="left", color=TEXT)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=0.8,
                 label="von Mises [MPa]")
    f = out / "fig3_skin_stress_maps.png"
    fig.savefig(f, dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append(f)

    # ---- 4. Peak stress per bay vs yield ------------------------------------
    bays = range(wing.n_ribs - 1)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
    groups = [("Box covers (skin)", lambda t: t["component"] == "skin" and t["section"] == "Box"),
              ("LE / TE skins", lambda t: t["component"] == "skin" and t["section"] != "Box"),
              ("Spar webs", lambda t: t["component"] == "spar")]
    for ax, (title, sel) in zip(axes, groups):
        for k, (name, col) in enumerate(zip(names, CASE_COLORS), start=1):
            res = results[k]
            peak = []
            for b in bays:
                v = [res.shell_von_mises[e.id] / 1e6 for e in model.elements.values()
                     if e.type == "CQUAD4" and e.tags.get("bay") == b and sel(e.tags)]
                peak.append(max(v) if v else np.nan)
            ax.plot(list(bays), peak, color=col, lw=2, marker="o", ms=5, label=name)
        ax.axhline(YIELD_7075, color=TEXT2, lw=1, ls="--")
        ax.text(0, YIELD_7075, " 7075-T6 yield 503 MPa", va="bottom", color=TEXT2, fontsize=8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("bay (root → tip)")
        _style(ax)
    axes[0].set_ylabel("peak von Mises [MPa]")
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.tight_layout()
    f = out / "fig4_peak_stress_per_bay.png"
    fig.savefig(f, dpi=150, bbox_inches="tight")
    plt.close(fig)
    files.append(f)
    return files


if __name__ == "__main__":
    raise SystemExit(main())
