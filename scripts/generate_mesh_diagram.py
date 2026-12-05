"""Generate mesh_radial_proposal.png — comparison current vs proposed rib mesh."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d


def naca4(m, p, t, n=80):
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yt = 5*t*(0.2969*x**0.5 - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1015*x**4)
    yc = np.where(x < p,
                  m/p**2*(2*p*x - x**2),
                  m/(1-p)**2*((1-2*p) + 2*p*x - x**2))
    theta = np.arctan(np.gradient(yc, x))
    xu = x - yt*np.sin(theta); yu = yc + yt*np.cos(theta)
    xl = x + yt*np.sin(theta); yl = yc - yt*np.cos(theta)
    return xu, yu, xl, yl


def make_section_pts(xu, yu, xl, yl, x0, x1):
    mask_u = (xu >= x0) & (xu <= x1)
    mask_l = (xl >= x0) & (xl <= x1)
    outer = np.concatenate([
        np.column_stack([xu[mask_u], yu[mask_u]]),
        np.column_stack([xl[mask_l][::-1], yl[mask_l][::-1]]),
    ])
    return outer


def offset_section(outer, d):
    from shapely.geometry import Polygon
    poly = Polygon(outer)
    inner_shape = poly.buffer(-d)
    if inner_shape.is_empty:
        return None
    ix, iy = inner_shape.exterior.xy
    return np.column_stack([ix[:-1], iy[:-1]])


def resample_closed(pts, n):
    closed = np.vstack([pts, pts[:1]])
    diffs = np.diff(closed, axis=0)
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(diffs[:, 0], diffs[:, 1]))])
    s = np.linspace(0, arc[-1], n, endpoint=False)
    x = np.interp(s, arc, closed[:, 0])
    y = np.interp(s, arc, closed[:, 1])
    return np.column_stack([x, y])


def ray_poly_intersect(apex, ray, poly_pts):
    """First intersection of ray (apex + t*ray, t>0) with closed polygon."""
    best_t = np.inf
    m = len(poly_pts)
    for k in range(m):
        p1 = poly_pts[k]
        p2 = poly_pts[(k+1) % m]
        d = p2 - p1
        denom = ray[0]*d[1] - ray[1]*d[0]
        if abs(denom) < 1e-12:
            continue
        diff = p1 - apex
        t_val = (diff[0]*d[1] - diff[1]*d[0]) / denom
        s_val = (diff[0]*ray[1] - diff[1]*ray[0]) / denom
        if t_val > 1e-6 and 0.0 <= s_val <= 1.0 and t_val < best_t:
            best_t = t_val
    if np.isinf(best_t):
        dists = np.linalg.norm(poly_pts - (apex + ray*0.01), axis=1)
        return poly_pts[np.argmin(dists)]
    return apex + best_t * ray


def radial_inner_ring(outer_pts, apex_idx, inner_pts):
    """Build inner ring by projecting radial rays from outer[apex_idx]."""
    n = len(outer_pts)
    apex = outer_pts[apex_idx]
    result = np.zeros((n, 2))
    for j in range(n):
        if j == apex_idx:
            dists = np.linalg.norm(inner_pts - apex, axis=1)
            result[j] = inner_pts[np.argmin(dists)]
        else:
            ray = outer_pts[j] - apex
            ray = ray / np.linalg.norm(ray)
            result[j] = ray_poly_intersect(apex, ray, inner_pts)
    return result


def radial_inner_solid(outer_pts, apex_idx, scale=0.05):
    apex = outer_pts[apex_idx]
    return apex + scale * (outer_pts - apex)


# ── Build airfoil ──────────────────────────────────────────────────────────────
xu, yu, xl, yl = naca4(0.04, 0.40, 0.12, n=90)
SPAR_X = [0.22, 0.62]
WALL = 0.018
N_LAYERS = 3

section_bounds = [(0.0, SPAR_X[0]), (SPAR_X[0], SPAR_X[1]), (SPAR_X[1], 1.0)]
apex_cols = ['#ff6b6b', None, '#ffd93d']

fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
fig.patch.set_facecolor('#0f0f0f')

titles_top = ['LE — Concéntrica (actual)', 'Box — Concéntrica (actual)', 'TE — Concéntrica (actual)']
titles_bot = ['LE — Radial desde apex', 'Box — Sin cambio', 'TE — Radial desde apex']

for row in range(2):
    for col in range(3):
        ax = axes[row][col]
        ax.set_facecolor('#16213e')
        ax.set_aspect('equal')
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
        for sp in ax.spines.values():
            sp.set_edgecolor('#333')

        x0, x1 = section_bounds[col]
        outer = make_section_pts(xu, yu, xl, yl, x0, x1)
        inner = offset_section(outer, WALL)

        # Outer fill + border
        ax.fill(outer[:, 0], outer[:, 1], color='#1e3a5f', zorder=1)
        closed_o = np.vstack([outer, outer[:1]])
        ax.plot(closed_o[:, 0], closed_o[:, 1], color='#4a9eff', lw=1.8, zorder=3)

        if inner is not None:
            ax.fill(inner[:, 0], inner[:, 1], color='#16213e', zorder=2)
            closed_i = np.vstack([inner, inner[:1]])
            ax.plot(closed_i[:, 0], closed_i[:, 1], color='#4a9eff', lw=0.9,
                    ls='--', alpha=0.5, zorder=3)

        n = len(outer)

        # Apex index
        mask_u = (xu >= x0) & (xu <= x1)
        n_upper = int(mask_u.sum())
        if col == 0:
            apex_idx = 0
        elif col == 2:
            apex_idx = n_upper - 1
        else:
            apex_idx = None

        if row == 0:
            # ── Concentric ────────────────────────────────────────────────
            if inner is not None:
                inner_r = resample_closed(inner, n)
            else:
                cx, cy = outer.mean(axis=0)
                inner_r = outer + 0.05 * (np.array([[cx, cy]]) - outer)

            rings = [outer]
            for layer in range(1, N_LAYERS + 1):
                t = layer / N_LAYERS
                rc = (1-t)*outer + t*inner_r
                rings.append(rc)

            line_col = '#88ccff'
            for k, ring in enumerate(rings[1:], 1):
                ring_c = np.vstack([ring, ring[:1]])
                ax.plot(ring_c[:, 0], ring_c[:, 1], color=line_col,
                        lw=0.8, alpha=0.5 + 0.15*k, zorder=4)
            # Radial spokes (one every 2 nodes)
            for j in range(0, n, 2):
                xs_spoke = [r[j, 0] for r in rings]
                ys_spoke = [r[j, 1] for r in rings]
                ax.plot(xs_spoke, ys_spoke, color=line_col,
                        lw=0.5, alpha=0.25, zorder=4)

        else:
            # ── Radial ────────────────────────────────────────────────────
            if apex_idx is not None:
                if inner is not None:
                    inner_r = radial_inner_ring(outer, apex_idx, inner)
                else:
                    inner_r = radial_inner_solid(outer, apex_idx)

                rings = [outer]
                for layer in range(1, N_LAYERS + 1):
                    t = layer / N_LAYERS
                    rc = (1-t)*outer + t*inner_r
                    rings.append(rc)

                line_col = '#ff9f43'
                for k, ring in enumerate(rings[1:], 1):
                    ring_c = np.vstack([ring, ring[:1]])
                    ax.plot(ring_c[:, 0], ring_c[:, 1], color=line_col,
                            lw=0.8, alpha=0.5 + 0.15*k, zorder=4)
                # Radial spokes — every node, highlighted
                for j in range(n):
                    xs_spoke = [r[j, 0] for r in rings]
                    ys_spoke = [r[j, 1] for r in rings]
                    ax.plot(xs_spoke, ys_spoke, color=line_col,
                            lw=0.6, alpha=0.45, zorder=4)

                # Mark apex
                apex_pt = outer[apex_idx]
                ax.scatter([apex_pt[0]], [apex_pt[1]], color=apex_cols[col],
                           s=60, zorder=6, marker='*')
                dx = 0.05 if col == 2 else -0.05
                ax.annotate('apex', xy=(apex_pt[0], apex_pt[1]),
                            xytext=(apex_pt[0]+dx, apex_pt[1]+0.018),
                            color=apex_cols[col], fontsize=7,
                            arrowprops=dict(arrowstyle='->', color=apex_cols[col], lw=0.9))

            else:
                # Box — same concentric, just grey hint
                if inner is not None:
                    inner_r = resample_closed(inner, n)
                else:
                    cx, cy = outer.mean(axis=0)
                    inner_r = outer + 0.05*(np.array([[cx, cy]]) - outer)
                rings = [outer]
                for layer in range(1, N_LAYERS + 1):
                    t = layer / N_LAYERS
                    rings.append((1-t)*outer + t*inner_r)
                lc = '#88ccff'
                for k, ring in enumerate(rings[1:], 1):
                    ring_c = np.vstack([ring, ring[:1]])
                    ax.plot(ring_c[:, 0], ring_c[:, 1], color=lc,
                            lw=0.8, alpha=0.5+0.15*k, zorder=4)
                for j in range(0, n, 2):
                    xs_s = [r[j, 0] for r in rings]
                    ys_s = [r[j, 1] for r in rings]
                    ax.plot(xs_s, ys_s, color=lc, lw=0.5, alpha=0.25, zorder=4)
                ax.text(0.5, 0.06, 'sin cambio', transform=ax.transAxes,
                        ha='center', va='bottom', color='#88ccff',
                        fontsize=8, style='italic')

        # Spar lines
        for sx in SPAR_X:
            if x0 - 0.01 <= sx <= x1 + 0.01:
                ax.axvline(sx, color='#e84393', lw=1.3, ls=':', alpha=0.7, zorder=5)

        title = titles_bot[col] if row == 1 else titles_top[col]
        ax.set_title(title, color='white', fontsize=9, pad=5)

# Row labels
for row, (label, color) in enumerate([
    ('ACTUAL\n(concéntrica)', '#88ccff'),
    ('PROPUESTO\n(radial en extremos)', '#ff9f43'),
]):
    fig.text(0.005, 0.73 - row*0.46, label, va='center', ha='left',
             color=color, fontsize=9, fontweight='bold', rotation=90)

fig.suptitle('Distribución radial en extremos de secciones de costilla',
             color='white', fontsize=13, fontweight='bold', y=0.99)

from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color='#88ccff', lw=1.5,
           label='Malla concéntrica (anillos paralelos al perfil)'),
    Line2D([0], [0], color='#ff9f43', lw=1.5,
           label='Malla radial (rayos desde apex LE / TE)'),
    Line2D([0], [0], color='#e84393', lw=1.2, ls=':',
           label='Largeros (separación de secciones)'),
    Line2D([0], [0], marker='*', color='#ffd93d', lw=0,
           markersize=9, label='Apex (LE / TE)'),
]
fig.legend(handles=legend_elements, loc='lower center', ncol=4,
           facecolor='#1a1a2e', edgecolor='#555', labelcolor='white',
           fontsize=8.5, bbox_to_anchor=(0.5, 0.005))

plt.tight_layout(rect=[0.02, 0.07, 1.0, 0.97])
plt.savefig('mesh_radial_proposal.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print('Saved: mesh_radial_proposal.png')
