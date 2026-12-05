"""
Mixed mesh: 3×2 grid comparing LE / Box / TE sections
 - Concentric current (left)  vs  Mixed proposed (right)
No gaps: body arcs and fan spokes share boundary nodes.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
from shapely.geometry import Polygon
from scipy.interpolate import interp1d

# ── Airfoil helper ────────────────────────────────────────────────────────────

def naca4(code='2412', n=120):
    m, p = int(code[0])/100, int(code[1])/10
    t = int(code[2:])/100
    x = 0.5*(1 - np.cos(np.linspace(0, np.pi, n)))
    yt = 5*t*(0.2969*x**0.5 - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)
    yc = np.where(x < p, m/p**2*(2*p*x-x**2), m/(1-p)**2*((1-2*p)+2*p*x-x**2)) if (m and p) else np.zeros(n)
    theta = np.arctan(np.gradient(yc, x))
    return (x - yt*np.sin(theta), yc + yt*np.cos(theta),
            x + yt*np.sin(theta), yc - yt*np.cos(theta))

# ── Section polygon ───────────────────────────────────────────────────────────

def section_poly(xu, yu, xl, yl, x0, x1, n_skin=40):
    fu = interp1d(xu, yu, kind='linear')
    fl = interp1d(xl, yl, kind='linear')
    x0u = max(x0, xu.min()); x1u = min(x1, xu.max())
    x0l = max(x0, xl.min()); x1l = min(x1, xl.max())
    xsu = np.linspace(x0u, x1u, n_skin)
    xsl = np.linspace(x0l, x1l, n_skin)
    upper = np.column_stack([xsu, fu(xsu)])
    lower = np.column_stack([xsl[::-1], fl(xsl[::-1])])
    return np.vstack([upper, lower])

def offset_poly(pts, d):
    p = Polygon(pts)
    inner = p.buffer(-d)
    if inner.is_empty or inner.geom_type == 'MultiPolygon':
        return None
    ix, iy = inner.exterior.xy
    return np.column_stack([ix[:-1], iy[:-1]])

def resample(pts, n):
    c = np.vstack([pts, pts[:1]])
    dl = np.hypot(*np.diff(c, axis=0).T)
    arc = np.concatenate([[0], np.cumsum(dl)])
    s = np.linspace(0, arc[-1], n, endpoint=False)
    return np.column_stack([np.interp(s, arc, c[:,0]),
                             np.interp(s, arc, c[:,1])])

# ── Corner detection ──────────────────────────────────────────────────────────

def find_corners(ring, thr_deg=18.0):
    """Return indices where the ring has a sharp turning angle (> thr_deg)."""
    n = len(ring)
    corners = []
    for i in range(n):
        v1 = ring[i] - ring[(i-1)%n]
        v2 = ring[(i+1)%n] - ring[i]
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        cos_t = np.clip(np.dot(v1/l1, v2/l2), -1, 1)
        turn = np.degrees(np.arccos(cos_t))
        if turn > thr_deg:
            corners.append(i)
    return corners

# ── Ray → polygon intersection ────────────────────────────────────────────────

def ray_hit(apex, ray, poly):
    best = np.inf
    m = len(poly)
    for k in range(m):
        p1, p2 = poly[k], poly[(k+1)%m]
        d = p2 - p1
        den = ray[0]*d[1] - ray[1]*d[0]
        if abs(den) < 1e-12: continue
        diff = p1 - apex
        t = (diff[0]*d[1] - diff[1]*d[0]) / den
        s = (diff[0]*ray[1] - diff[1]*ray[0]) / den
        if t > 1e-6 and 0 <= s <= 1 and t < best:
            best = t
    return None if np.isinf(best) else apex + best*ray

# ── Mixed mesh (body concentric + fan at corners) ─────────────────────────────

def fan_inner_nodes(outer_r, inner_raw, apex_idx, zone_indices):
    apex = outer_r[apex_idx]
    result = []
    for j in zone_indices:
        if j == apex_idx:
            dists = np.linalg.norm(inner_raw - apex, axis=1)
            result.append(inner_raw[np.argmin(dists)])
        else:
            ray = outer_r[j] - apex
            nrm = np.linalg.norm(ray)
            if nrm < 1e-10:
                dists = np.linalg.norm(inner_raw - apex, axis=1)
                result.append(inner_raw[np.argmin(dists)])
                continue
            hit = ray_hit(apex, ray/nrm, inner_raw)
            if hit is not None:
                result.append(hit)
            else:
                dists = np.linalg.norm(inner_raw - outer_r[j], axis=1)
                result.append(inner_raw[np.argmin(dists)])
    return np.array(result)

def draw_mesh(ax, outer_r, inner_r, inner_raw, corners, fan_h, n_layers,
              mode='concentric'):
    N = len(outer_r)

    # ── Corner zone sets (with boundary nodes shared with body arcs) ──────────
    # Each zone: (ci-fan_h) .. (ci+fan_h)  inclusive
    # boundary = ci ± fan_h → included in BOTH body arcs and fan spokes
    corner_interior = set()
    corner_boundary = set()
    for ci in corners:
        for i in range(-fan_h, fan_h + 1):
            j = (ci + i) % N
            if abs(i) == fan_h:
                corner_boundary.add(j)
            else:
                corner_interior.add(j)
    all_corner = corner_interior | corner_boundary
    body_nodes  = [j for j in range(N) if j not in corner_interior]
    # body_nodes includes boundary nodes → no gap at transitions

    # ── Full concentric rings (used in both modes for body) ───────────────────
    def align_inner(inner):
        d = np.linalg.norm(inner - outer_r[0], axis=1)
        return np.roll(inner, -int(np.argmin(d)), axis=0)

    inner_conc = align_inner(resample(inner_raw, N))

    rings = [outer_r]
    for layer in range(1, n_layers + 1):
        t = layer / n_layers
        rings.append((1-t)*outer_r + t*inner_conc)

    C_CONC   = '#5599dd'
    C_RADIAL = '#ff9f43'
    C_ARC    = '#ffd93d'
    C_CORNER = '#ff6b6b'
    WALL_COL = '#1e3a5f'
    CAV_COL  = '#0d0d1a'

    if mode == 'concentric':
        # All rings + all spokes
        for k, ring in enumerate(rings[1:], 1):
            rc = np.vstack([ring, ring[:1]])
            ax.plot(rc[:,0], rc[:,1], color=C_CONC, lw=0.8,
                    alpha=0.4 + 0.1*k, zorder=3)
        for j in range(N):
            xs = [r[j,0] for r in rings]; ys = [r[j,1] for r in rings]
            ax.plot(xs, ys, color=C_CONC, lw=0.45, alpha=0.28, zorder=3)

        # Highlight corner zones
        for ci in corners:
            zone = [(ci+i)%N for i in range(-fan_h, fan_h+1)]
            for k in range(n_layers):
                r0, r1 = rings[k], rings[k+1]
                for idx in range(len(zone)-1):
                    j, j1 = zone[idx], zone[idx+1]
                    q = np.array([r0[j], r0[j1], r1[j1], r1[j]])
                    ax.fill(q[:,0], q[:,1], color=C_CORNER, alpha=0.18, zorder=4)
                    ax.plot(np.append(q[:,0], q[0,0]),
                            np.append(q[:,1], q[0,1]),
                            color=C_CORNER, lw=0.6, alpha=0.55, zorder=4)
            ax.scatter([outer_r[ci,0]], [outer_r[ci,1]], color=C_CORNER,
                       s=35, zorder=7, marker='s')

    else:  # mixed
        # ── Body: concentric rings, only in body segments ─────────────────────
        # Spokes for body nodes
        for j in body_nodes:
            if j not in all_corner:  # skip interior corner nodes
                xs = [r[j,0] for r in rings]; ys = [r[j,1] for r in rings]
                ax.plot(xs, ys, color=C_CONC, lw=0.5, alpha=0.3, zorder=3)

        # Body arcs between consecutive body nodes
        # (body_nodes includes boundary nodes so arcs connect up to corner edge)
        for k, ring in enumerate(rings[1:], 1):
            segs, cur = [], []
            all_bn = set(body_nodes)
            for j in list(range(N)) + [body_nodes[0]]:
                if j in all_bn:
                    cur.append(j)
                else:
                    if len(cur) >= 2:
                        segs.append(cur)
                    cur = []
            if len(cur) >= 2:
                segs.append(cur)
            for seg in segs:
                pts = ring[seg]
                ax.plot(pts[:,0], pts[:,1], color=C_CONC,
                        lw=0.85, alpha=0.38 + 0.11*k, zorder=3)

        # ── Corner fans ────────────────────────────────────────────────────────
        for ci in corners:
            zone = [(ci+i)%N for i in range(-fan_h, fan_h+1)]
            fi = fan_inner_nodes(outer_r, inner_raw, ci, zone)

            # Winding guard
            d0 = fi[0] - outer_r[ci]; d1 = fi[-1] - outer_r[ci]
            cross_fi = d0[0]*d1[1] - d0[1]*d1[0]
            e0 = outer_r[(ci+1)%N] - outer_r[ci]
            e1 = outer_r[(ci-1)%N] - outer_r[ci]
            cross_o  = e0[0]*e1[1] - e0[1]*e1[0]
            if (cross_fi >= 0) != (cross_o >= 0):
                fi = fi[::-1]

            fan_outer = outer_r[zone]
            fan_rings = [fan_outer]
            for layer in range(1, n_layers + 1):
                t = layer / n_layers
                fan_rings.append((1-t)*fan_outer + t*fi)

            nf = len(zone)

            # Fill fan quads
            for k in range(n_layers):
                r0f, r1f = fan_rings[k], fan_rings[k+1]
                for j in range(nf-1):
                    q = np.array([r0f[j], r0f[j+1], r1f[j+1], r1f[j]])
                    ax.fill(q[:,0], q[:,1], color=C_RADIAL, alpha=0.12, zorder=3)

            # Fan arcs
            for k, fr in enumerate(fan_rings[1:], 1):
                ax.plot(fr[:,0], fr[:,1], color=C_RADIAL,
                        lw=0.9, alpha=0.42 + 0.13*k, zorder=4)

            # Fan spokes
            for j in range(nf):
                xs = [fr[j,0] for fr in fan_rings]
                ys = [fr[j,1] for fr in fan_rings]
                ax.plot(xs, ys, color=C_RADIAL, lw=0.7, alpha=0.5, zorder=4)

            # Inner arc (curvature target)
            ax.plot(fi[:,0], fi[:,1], color=C_ARC, lw=1.5, alpha=0.88, zorder=5)
            ax.scatter([outer_r[ci,0]], [outer_r[ci,1]],
                       color=C_CORNER, s=40, zorder=8, marker='s')


# ── Build geometry ────────────────────────────────────────────────────────────
xu, yu, xl, yl = naca4('2412', n=150)
SPARS  = [0.25, 0.65]
WALL   = 0.022   # fraction of chord
N_RING = 64
N_LAY  = 3
FAN_H  = 5

sections = {
    'LE':  (0.0,       SPARS[0]),
    'Box': (SPARS[0],  SPARS[1]),
    'TE':  (SPARS[1],  1.0),
}

# ── Figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(3, 2, figsize=(13, 12))
fig.patch.set_facecolor('#0a0a18')

row_labels = ['Sección LE', 'Sección Box', 'Sección TE']
col_labels  = ['Concéntrico — actual', 'Mixto — propuesto']

C_CONC   = '#5599dd'
C_RADIAL = '#ff9f43'
C_ARC    = '#ffd93d'
C_CORNER = '#ff6b6b'

for row, (sec_name, (x0, x1)) in enumerate(sections.items()):
    outer_pts = section_poly(xu, yu, xl, yl, x0, x1, n_skin=50)
    inner_raw = offset_poly(outer_pts, WALL * (x1-x0))
    assert inner_raw is not None, f"offset collapsed for {sec_name}"

    outer_r  = resample(outer_pts, N_RING)
    # Align inner start
    inner_a  = np.roll(inner_raw,
                       -int(np.argmin(np.linalg.norm(inner_raw - outer_r[0], axis=1))),
                       axis=0)

    # Detect corners (sharp turns in the outer ring)
    raw_corners = find_corners(outer_r, thr_deg=15.0)

    # Merge nearby corner detections (within 3 nodes → take center)
    merged = []
    used = set()
    for ci in sorted(raw_corners):
        if ci in used: continue
        cluster = [c for c in raw_corners if abs(c - ci) <= 3]
        center = int(np.mean(cluster))
        merged.append(center)
        used.update(cluster)
    corners = merged

    for col, mode in enumerate(['concentric', 'mixed']):
        ax = axes[row][col]
        ax.set_facecolor('#0d0d1a')
        ax.set_aspect('equal')
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for sp in ax.spines.values(): sp.set_edgecolor('#1a1a3a')

        # Background fills
        ax.fill(outer_r[:,0], outer_r[:,1], color='#1e3a5f', zorder=1)
        ax.fill(inner_a[:,0], inner_a[:,1], color='#0d0d1a', zorder=2)

        # Mesh
        draw_mesh(ax, outer_r, None, inner_a, corners, FAN_H, N_LAY, mode)

        # Outer/inner boundary
        oc = np.vstack([outer_r, outer_r[:1]])
        ax.plot(oc[:,0], oc[:,1], color='#4a9eff', lw=1.8, zorder=6)
        ic = np.vstack([inner_a, inner_a[:1]])
        ax.plot(ic[:,0], ic[:,1], color='#4a9eff', lw=1.0, ls='--',
                alpha=0.55, zorder=6)

        # Title + row label
        title = f'{sec_name}  —  {col_labels[col]}'
        ax.set_title(title, color='white', fontsize=9.5, pad=6)

        # Corner count annotation
        ax.text(0.02, 0.96, f'{len(corners)} esquinas detectadas',
                transform=ax.transAxes, ha='left', va='top',
                color=C_CORNER, fontsize=7.5,
                bbox=dict(fc='#1a0808', ec=C_CORNER, boxstyle='round,pad=0.25',
                          alpha=0.85))

# ── Legend ────────────────────────────────────────────────────────────────────
fig.suptitle(
    'Mallado mixto — comparativa por tipo de sección\n'
    'Abanico radial desde vértices exteriores → curvatura de cavidad interior',
    color='white', fontsize=12, fontweight='bold', y=1.005,
)

legend_elements = [
    mpatches.Patch(fc='#1e3a5f', ec='#4a9eff',  label='Pared sección'),
    mpatches.Patch(fc='#0d0d1a', ec='#4a9eff',  label='Cavidad interior'),
    Line2D([0],[0], color=C_CONC,   lw=1.4, label='Concéntrico (zona recta)'),
    Line2D([0],[0], color=C_RADIAL, lw=1.4, label='Abanico radial (esquina)'),
    Line2D([0],[0], color=C_ARC,    lw=1.4, label='Arco inner (target)'),
    Line2D([0],[0], marker='s', color=C_CORNER, lw=0, ms=8,
           label='Vértice exterior (origen)'),
]
fig.legend(handles=legend_elements, loc='lower center', ncol=6,
           facecolor='#131326', edgecolor='#444', labelcolor='white',
           fontsize=8.5, bbox_to_anchor=(0.5, -0.025))

plt.tight_layout(rect=[0, 0.04, 1, 1])
plt.savefig('mesh_mixed_proposal.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print('Saved: mesh_mixed_proposal.png')
