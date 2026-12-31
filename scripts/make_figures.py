"""Draws the seven figures of the article at the text width of the journal (516 pt = 7.14 in). Reads results/figure_data.json, writes results/figures/fig_*.pdf.

usage: python scripts/make_figures.py [fig_attack fig_method fig_main fig_power fig_inside fig_tailored fig_real]
The figures use the Inter font (environment variable INTER: folder with Inter-*.otf or Inter-*.ttf) and the default font of matplotlib without it."""
import glob, json, os, sys, tempfile
import numpy as np, matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyBboxPatch, Circle, Polygon, Rectangle, PathPatch, Wedge, FancyArrowPatch, Arc
from matplotlib.path import Path
from fontTools.ttLib import TTFont, newTable
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from scipy.interpolate import splprep, splev
from scipy.spatial import ConvexHull
from scipy.stats import gaussian_kde

import _path  # noqa: F401
from recount.config import RESULTS

INTER = os.environ.get('INTER', '/usr/share/fonts/opentype/inter')


def truetype(src):
    """TrueType copy of an OpenType font with cubic outlines, so that the PDF embeds plain TrueType."""
    dst = os.path.join(tempfile.gettempdir(), 'inter_truetype', os.path.basename(src)[:-4] + '.ttf')
    if os.path.exists(dst): return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True); F = TTFont(src); order, gs, G = F.getGlyphOrder(), F.getGlyphSet(), {}
    for n in order: p = TTGlyphPen(gs); gs[n].draw(Cu2QuPen(p, F['head'].unitsPerEm / 1000, reverse_direction=True)); G[n] = p.glyph()
    F['loca'], F['glyf'] = newTable('loca'), newTable('glyf'); F['glyf'].glyphOrder, F['glyf'].glyphs = order, G; F['hmtx'].metrics = {n: (w, G[n].xMin if hasattr(G[n], 'xMin') else 0) for n, (w, _) in F['hmtx'].metrics.items()}
    m = F['maxp']; m.tableVersion = 0x00010000
    for k in ('maxTwilightPoints', 'maxStorage', 'maxFunctionDefs', 'maxInstructionDefs', 'maxStackElements', 'maxSizeOfInstructions', 'maxPoints', 'maxContours', 'maxCompositePoints', 'maxCompositeContours', 'maxComponentElements', 'maxComponentDepth'): setattr(m, k, 0)
    m.maxZones = 1; F['post'].formatType = 2.0; F['post'].extraNames, F['post'].mapping = [], {}; F['post'].glyphOrder = order
    for t in ('CFF ', 'CFF2', 'VORG', 'DSIG'):
        if t in F: del F[t]
    F.sfntVersion = '\x00\x01\x00\x00'; F.save(dst); return dst


fm.fontManager.ttflist = [e for e in fm.fontManager.ttflist if e.name != 'Inter']
for f in glob.glob(INTER + '/Inter-*.otf'): fm.fontManager.addfont(truetype(f))
for f in glob.glob(INTER + '/Inter-*.ttf'): fm.fontManager.addfont(f)
W = 516 / 72.27                                                             # text width in inches
S, B, P = 8, 8.5, 9.5                                                       # type sizes in pt: small text and ticks, labels, panel letters (body text: 10 pt)
INK, GRAY, LIGHT, SAND = '#22262E', '#5C6472', '#D5D9E0', '#F4F0E6'
NAVY, BRICK, OCHRE, GREEN, TEAL, PLUM, SLATE, RUST = '#1F4172', '#A63D40', '#A87514', '#357359', '#1F7480', '#6C4B7F', '#667184', '#B8632F'
GW = ['#4E79A7', '#C2703D', '#5B9A72', '#8B6BA8', '#C29A20', '#3F9AA5', '#B5626A', '#7A8B45', '#8A6D5A', '#6C7FBF', '#A8894C', '#5E7D8C']
mpl.rcParams.update({'font.family': 'Inter', 'font.size': S, 'mathtext.fontset': 'custom', 'mathtext.rm': 'Inter', 'mathtext.it': 'Inter:italic', 'mathtext.bf': 'Inter:bold', 'mathtext.cal': 'Inter:italic', 'mathtext.fallback': 'stixsans',
    'axes.labelsize': B, 'axes.titlesize': B, 'axes.titleweight': 'medium', 'axes.titlepad': 3, 'xtick.labelsize': S, 'ytick.labelsize': S, 'legend.fontsize': S, 'legend.frameon': False, 'legend.borderpad': 0,
    'axes.edgecolor': INK, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
    'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8, 'axes.labelpad': 1.8, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42, 'axes.axisbelow': True, 'grid.color': '#E4E6EB', 'grid.linewidth': .55,
    'lines.solid_capstyle': 'round', 'hatch.linewidth': .5})
cmap = lambda *c: LinearSegmentedColormap.from_list('m', c)
HEAT = cmap('#DB8579', '#E7AB9A', '#F2D5C1', '#F7F1E5', '#CFDEE1', '#A5C5D3', '#7FAAC8')
DIV = cmap('#A8484C', '#CE8779', '#F0D9CC', '#FAF8F3', '#CBDAE4', '#7C9FBD', '#35608F')
SEQ = cmap('#F6F1E7', '#E3D3B0', '#A9BFC4', '#6E97B0', '#2F5583')
NAMES = {'TrimmedMean': 'Trimmed mean', 'MultiKrum': 'Multi-Krum', 'CenteredClip': 'Centered clip', 'TwoLevel': 'Two-level', 'MultiMetrics': 'Multi-metrics'}
DASH, DOT = (0, (3, 1.4)), (0, (1.2, 1.3))
nice = lambda r: NAMES.get(r.replace('device:', ''), r.replace('device:', ''))
NAMES.update({'RHFL': 'R-HFL', 'NormBound': 'Norm bound', 'RECOUNT+': 'RECOUNT + clean data', 'sketch:FLAME': 'FLAME', 'sketch:MultiKrum': 'Multi-Krum', 'sketch:RFA': 'RFA', 'sketch:FoolsGold': 'FoolsGold', 'sketch:FLTrust': 'FLTrust, sketch'})
group = lambda r: 'own' if r == 'RECOUNT' else 'clean' if r in ('RECOUNT+', 'device:FLTrust', 'sketch:FLTrust') else 'sketch' if r.startswith('sketch:') or r == 'NormBound' else 'device' if r.startswith('device:') else 'hier' if r in ('SHFL', 'RHFL', 'FedAegis') else 'gate'
COL = dict(own=NAVY, clean=OCHRE, sketch=PLUM, device=TEAL, hier=RUST, gate=SLATE)
num_ = lambda v: f'{v:g}'
J = json.load(open(RESULTS / 'figure_data.json')) if (RESULTS / 'figure_data.json').exists() else {}     # fig_method does not need results


def shade(c, k):
    """k > 0: mix with white, k < 0: darken."""
    r = np.array(to_rgb(c)); return tuple(r + (1 - r) * k) if k > 0 else tuple(r * (1 + k))


class Sheet:
    """A figure whose axes and texts are placed in inches."""
    def __init__(s, name, H): s.name, s.H = name, H; s.f = plt.figure(figsize=(W, H)); assert H <= W * 9 / 21
    def ax(s, x, y, w, h): return s.f.add_axes([x / W, y / s.H, w / W, h / s.H])
    def txt(s, x, y, t, size=S, c=INK, **k): k = {'ha': 'left', 'va': 'center', **k}; return s.f.text(x / W, y / s.H, t, fontsize=size, color=c, **k)
    def letters(s, L): [s.txt(x, y, t, P, fontweight='bold') for t, x, y in L]
    def save(s): (RESULTS / 'figures').mkdir(parents=True, exist_ok=True); s.f.savefig(RESULTS / 'figures' / f'{s.name}.pdf'); return s.f


# ------------------------------------------------------------------------------------------------ Fig. 1
def fig_attack():
    d = J['attack']; H = 2.62; F = Sheet('fig_attack', H); pos, es, h, p, v = (np.array(d[k]) for k in ('position', 'gateway', 'honest', 'attacked', 'class_share_of_device')); M = len(es)
    bad = np.array(d['malicious']) == 1; both = np.r_[pos, es]; xl = (both[:, 0].min() - .2, both[:, 0].max() + .2); yl = (both[:, 1].min() - .35, both[:, 1].max() + .25); mh = 2.235; mw = mh * (xl[1] - xl[0]) / (yl[1] - yl[0])      # one scale in both directions

    def blob(ax, Q, col):
        Q = np.unique(Q.round(4), axis=0)
        if len(Q) < 3: return
        q = Q[ConvexHull(Q).vertices]; m = q.mean(0); q = m + (q - m) * (1 + .10 / np.maximum(np.linalg.norm(q - m, axis=1, keepdims=True), .1)); q = np.r_[q, q[:1]]
        t, _ = splprep(q.T, s=0, per=True, k=min(3, len(q) - 1)); q = np.array(splev(np.linspace(0, 1, 160), t)).T; ax.add_patch(Polygon(q, fc=col, ec='none', alpha=.10, zorder=1)); ax.add_patch(Polygon(q, fc='none', ec=col, lw=.6, alpha=.55, zorder=1.1))

    def draw(ax, a, ref=None):
        ax.set_facecolor('#FAF8F2'); [q.set_visible(False) for q in ax.spines.values()]; ax.set_xticks([]); ax.set_yticks([]); mv = np.zeros(len(a), bool) if ref is None else a != ref
        for g in range(M): blob(ax, np.r_[pos[a == g], es[g:g + 1]], GW[g])
        ax.add_collection(LineCollection(np.stack([pos[~mv], es[a[~mv]]], 1), colors=[GW[g] for g in a[~mv]], lw=.75, alpha=.8, zorder=2)); ax.add_collection(LineCollection(np.stack([pos[mv], es[a[mv]]], 1), colors=BRICK, lw=1.15, zorder=2.5, linestyles=DASH))
        o = np.array([i for i in np.argsort(v) if not bad[i]]); sm, big = o[v[o] <= .1], o[v[o] > .1]; ax.scatter(*pos[bad].T, s=17, marker='x', c=INK, lw=1.15, zorder=4.5); ax.scatter(*pos[sm].T, s=5, fc='white', ec=INK, lw=.5, zorder=3); ax.scatter(*pos[big].T, s=9 + 60 * v[big], c=[HEAT(.30 - .30 * x) for x in v[big]], ec=shade(BRICK, .1), lw=.5, zorder=4)
        ax.scatter(*es.T, marker='^', s=42, c=GW[:M], ec=INK, lw=.7, zorder=5); ax.set_xlim(*xl); ax.set_ylim(*yl)
    y0 = .195; A = F.ax(0, y0, mw, mh); C2 = F.ax(mw + .07, y0, mw, mh); draw(A, h); draw(C2, p, h); ty = H - .10
    F.txt(.17, ty, 'Honest assignment', B, fontweight='semibold'); F.txt(mw + .24, ty, f'Attacked, {int((h != p).sum())} devices moved', B, BRICK, fontweight='semibold')
    A.plot([xl[0] + .2, xl[0] + 1.2], [yl[0] + .20] * 2, color=INK, lw=1.5, solid_capstyle='butt'); A.text(xl[0] + 1.32, yl[0] + .19, '1 km', fontsize=S, va='center')
    K = F.ax(0, 0, 4.4, .18); K.axis('off'); K.set_xlim(0, 4.4); K.set_ylim(0, .18); K.scatter([.07], [.085], marker='^', s=28, c='#C3C8D1', ec=INK, lw=.6); K.text(.15, .082, 'gateway', fontsize=S, va='center')
    K.scatter([.72, .83, .96, 1.11], [.085] * 4, s=[5, 15, 33, 65], c=['white'] + [HEAT(.30 - .30 * x) for x in (.1, .4, .93)], ec=[INK] + [shade(BRICK, .1)] * 3, lw=.5); K.text(1.21, .082, 'honest device, by class share', fontsize=S, va='center')
    K.scatter([2.88], [.085], s=17, marker='x', c=INK, lw=1.15); K.text(2.96, .082, 'malicious', fontsize=S, va='center'); K.plot([3.50, 3.70], [.085] * 2, color=BRICK, lw=1.15, ls=DASH); K.text(3.74, .082, 'moved', fontsize=S, va='center')
    # share of the class behind each gateway
    sh = np.array(d['share']); o = np.argsort(-sh[1]); xc = 2 * mw + .07 + .31; C = F.ax(xc, .36, .98, H - .20 - .36); y = np.arange(M)
    C.barh(y - .20, sh[0][o], .36, color=[shade(GW[g], .62) for g in o], lw=0); C.barh(y + .20, sh[1][o], .36, color=[GW[g] for g in o], lw=0); C.set_ylim(M - .5, -.6); C.set_yticks([]); C.set_xlabel('Share of class (%)'); C.set_xlim(0, sh.max() * 1.18); C.set_xticks([0, 20, 40])
    C.scatter([-.05] * M, y, marker='^', s=24, c=[GW[g] for g in o], ec=INK, lw=.55, transform=C.get_yaxis_transform(), clip_on=False, zorder=6); F.txt(xc, ty, 'By gateway', B, fontweight='semibold')
    C.text(1.02, .345, 'pale: honest\nfull: attacked', transform=C.transAxes, ha='right', va='center', fontsize=S, color=GRAY, linespacing=1.2)
    # recall over the rounds
    xd = xc + 1.45; wd = W - .06 - xd; pit = (H - .20 - .36 + .07) / 4
    for i, r in enumerate(d['recall']):
        D = F.ax(xd, .36 + (3 - i) * pit, wd, pit - .07); a, b = (np.array(d['recall'][r][k]) for k in ('honest', 'attacked')); x = np.arange(1, len(a) + 1); own = r == 'RECOUNT'; D.grid(axis='y'); D.fill_between(x, b, a, where=a >= b, color='#F6E6E4', lw=0)
        D.plot(x, a, color=SLATE, lw=1.4, ls=DASH, zorder=4 if own else 3); D.plot(x, b, color=NAVY if own else BRICK, lw=1.6); D.set_ylim(-4, 104); D.set_xlim(0, len(a) + 1); D.set_yticks([0, 50, 100], ['0', '', '100']); D.set_xticks([0, 10, 20, 30]); D.text(.02, .96, nice(r), transform=D.transAxes, ha='left', va='top', fontweight='bold' if own else 'semibold', color=NAVY if own else GRAY)
        if i < 3: D.set_xticklabels([])
        else: D.set_xlabel('Round')
    F.txt(xd - .345, .36 + 2 * pit - .03, 'Recall of the class (%)', B, rotation=90, ha='center')
    for x, s, c, l in ((-.04, 'honest', SLATE, DASH), (.56, 'attacked', BRICK, '-')): F.f.add_artist(plt.Line2D([(xd + x) / W, (xd + x + .16) / W], [ty / H] * 2, color=c, lw=1.5, ls=l)); F.txt(xd + x + .185, ty, s, S, shade(c, -.1))
    F.letters([('a', .02, ty), ('b', mw + .09, ty), ('c', xc - .19, ty), ('d', xd - .40, ty)]); return F.save()


# ------------------------------------------------------------------------------------------------ Fig. 2
def fig_method():
    H = 2.80; F = Sheet('fig_method', H); ax = F.f.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off'); rng = np.random.default_rng(4); CB, CG, CD = '#8FA6C8', '#85B59B', '#CDAE68'; R0 = W - .06      # right edge

    def box(x, y, w, h, ec, r=.05, z=2, lw=.7): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc='white', ec=ec, lw=lw, zorder=z))
    def txt(x, y, s, c=INK, size=S, ha='center', w='normal', z=9, **k): return ax.text(x, y, s, fontsize=size, color=c, ha=ha, va='center', fontweight=w, zorder=z, **k)
    def path(pts, c=INK, lw=1.1, r=.05, head=True, ls='-', z=5, ms=6):
        q = [np.array(p, float) for p in pts]; V, K = [q[0]], [Path.MOVETO]
        for a, b, d in zip(q[:-2], q[1:-1], q[2:]): la, ld = np.linalg.norm(a - b), np.linalg.norm(d - b); t = min(r, la / 2, ld / 2); V += [b + (a - b) / la * t, b, b + (d - b) / ld * t]; K += [Path.LINETO, Path.CURVE3, Path.CURVE3]
        V.append(q[-1]); K.append(Path.LINETO)
        if ls == '-' or not head: ax.add_patch(FancyArrowPatch(path=Path(V, K), arrowstyle='-|>' if head else '-', mutation_scale=ms, lw=lw, color=c, zorder=z, ls=ls, shrinkA=0, shrinkB=0, capstyle='round', joinstyle='round')); return
        e = q[-1] - q[-2]; e = e / np.linalg.norm(e); V[-1] = q[-1] - .05 * e; ax.add_patch(PathPatch(Path(V, K), fc='none', ec=c, lw=lw, ls=ls, zorder=z)); n = np.array([-e[1], e[0]]); ax.add_patch(Polygon([q[-1], q[-1] - .06 * e + .03 * n, q[-1] - .06 * e - .03 * n], fc=c, ec=c, lw=.4, zorder=z))
    def card(n, x, y, w, h, title, c, ec): box(x, y, w, h, ec); ax.add_patch(Circle((x, y + h), .075, fc='white', ec=c, lw=1, zorder=11)); txt(x, y + h - .004, str(n), c, w='bold', z=12); txt(x + .115, y + h - .083, title, c, ha='left', w='semibold'); return x
    def grid(x, y, w, h, M, cm, lim): n, m = M.shape; ax.pcolormesh(np.linspace(x, x + w, m + 1), np.linspace(y + h, y, n + 1), M, cmap=cm, vmin=-lim, vmax=lim, edgecolors='white', lw=.35, zorder=4)
    def net(xs, yc, fc, ec):
        ys = [[-.08, 0, .08], [-.12, -.04, .04, .12], [-.05, .05]]
        for a in range(2): [ax.plot([xs[a], xs[a + 1]], [yc + p, yc + q], color=ec, lw=.45, zorder=3) for p in ys[a] for q in ys[a + 1]]
        for a in range(3): [ax.add_patch(Circle((xs[a], yc + p), .024, fc=fc, ec=INK, lw=.5, zorder=4)) for p in ys[a]]
    def seal(x, y, c):                                                      # signature of the device
        t = np.linspace(0, 2 * np.pi, 97); r = .062 * (1 + .09 * np.cos(12 * t)); ax.add_patch(Polygon(np.c_[x + r * np.cos(t), y + r * np.sin(t)], fc=c, ec='none', zorder=6)); ax.plot([x - .027, x - .007, x + .030], [y - .002, y - .023, y + .023], color='white', lw=1.1, zorder=7, solid_capstyle='round', solid_joinstyle='round')
    # lanes
    y1, y2, y3 = .145, 1.045, 1.855; h1, h2, h3 = .67, .605, .775; DARK = {'d': '#7A5C15', 'g': '#2A5E43', 's': NAVY}
    for y, h, fc, tab, s, c, x, w in ((.02, .88, '#FAF5EA', '#EADFC2', 'Devices', DARK['d'], 0, 4.02), (.95, .785, '#EDF4F0', '#CFE2D7', 'Gateways', DARK['g'], 0, W), (1.785, .995, '#ECF1F8', '#CFDBEB', 'Server', NAVY, 0, W), (.02, .88, '#ECF1F8', '#CFDBEB', 'Server', NAVY, 4.10, W - 4.10)):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=.06', fc=fc, ec='none', zorder=0)); ax.add_patch(FancyBboxPatch((x, y), .17, h, boxstyle='round,pad=0,rounding_size=.06', fc=tab, ec='none', zorder=.5)); txt(x + .087, y + h / 2, s, c, w='semibold', rotation=90)
    # assignment
    cols = GW[:4]; gx = np.array([.46, .93, 1.40, 1.87]); gy = 1.20; dx = np.linspace(.32, 2.01, 12); dy = .555 + .095 * (np.arange(12) % 2); att = [0, 0, 1, 0, 1, 1, 2, 1, 2, 3, 3, 3]; mix = rng.dirichlet([.35] * 4, 12); cc = ['#CFAE5C', '#6E97B5', '#B96B70', '#8FB29B']
    for i in range(12): ax.plot([dx[i], gx[att[i]]], [dy[i], gy - .09], color=cols[att[i]], lw=1.1, zorder=2.5)
    for i, g in {6: 3, 2: 0}.items(): ax.plot([dx[i], gx[g]], [dy[i], gy - .09], color=BRICK, lw=1.3, ls=(0, (2.2, 1.5)), zorder=2.6)
    for i in range(12):
        th = 90.
        for m, c in zip(mix[i], cc): ax.add_patch(Wedge((dx[i], dy[i]), .058, th, th + 360 * m, fc=c, ec='white', lw=.35, zorder=4)); th += 360 * m
        ax.add_patch(Circle((dx[i], dy[i]), .058, fc='none', ec=INK, lw=.6, zorder=4.2))
    for g, c in zip(gx, cols):
        ax.add_patch(Polygon([[g - .07, gy - .09], [g + .07, gy - .09], [g, gy + .07]], fc=shade(c, .25), ec=INK, lw=.7, zorder=5, joinstyle='round')); ax.add_patch(Circle((g, gy + .08), .02, fc=INK, ec='none', zorder=5))
        for q in (.052, .09): [ax.add_patch(Arc((g, gy + .08), 2 * q, 2 * q, theta1=t - 38, theta2=t + 38, color=INK, lw=.7, zorder=5)) for t in (0, 180)]
    txt(1.17, 1.635, 'Assignment', DARK['g'], w='semibold'); txt(1.17, 1.50, 'decides only who adds what', GRAY); txt(1.17, .40, 'devices and their class mixes', GRAY); ax.plot([.42, .61], [.225] * 2, color=BRICK, lw=1.3, ls=(0, (2.2, 1.5)), zorder=4); txt(.66, .22, 'changed by the attacker', BRICK, ha='left')
    # 1 local training
    x = card(1, 2.24, y1, 1.70, h1, 'Local training', DARK['d'], CD); m = y1 + .355
    for i, (v, c) in enumerate(zip([.05, .25, .10, .03], cc)): ax.add_patch(Rectangle((x + .11 + .085 * i, m - .13), .066, v + .02, fc=c, ec='none', zorder=4))
    ax.plot([x + .09, x + .46], [m - .13] * 2, color=INK, lw=.7, zorder=4); net((x + .62, x + .80, x + .98), m, '#F2DDA6', '#C4B489'); path([(x + .47, m), (x + .58, m)], lw=.9, ms=5); path([(x + 1.02, m), (x + 1.14, m)], lw=.9, ms=5)
    uv = rng.normal(size=(9, 1)); grid(x + 1.19, m - .15, .09, .31, uv, DIV, 2); txt(x + 1.47, m, r'update $\Delta_i$'[7:], size=B); txt(x + .85, y1 + .095, r'$\theta \leftarrow \theta-\eta\,\nabla\ell_i+a\,u/H$')
    # 2 the gateway holds the update
    x = card(2, 2.24, y2, 1.38, h2, 'Hold the update', DARK['g'], CG); o = np.array([x + .30, y2 + .305]); R = .135; ax.add_patch(Circle(o, R, fc='#EEF6F1', ec=DARK['g'], lw=.85, ls=(0, (3, 1.6)), zorder=3)); u = lambda a: np.array([np.cos(np.radians(a)), np.sin(np.radians(a))])
    for a, l in ((20, .118), (75, .096), (130, .126), (205, .075), (300, .110)): path([o, o + l * u(a)], NAVY, .85, ms=4.2, z=4)
    path([o, o + R * u(-18)], BRICK, 1.05, ms=4.2, z=4.3); ax.plot(*zip(o + (R + .012) * u(-18), o + (R + .09) * u(-18)), color=BRICK, lw=1, ls=(0, (1.2, 1.2)), zorder=4); txt(x + .92, y2 + .385, r'$\Vert\Delta_i\Vert\,\leq\,\tau$'); txt(x + .92, y2 + .245, 'for all devices', GRAY); txt(x + .69, y2 + .085, 'update stays here', GRAY)
    # 3 signed sketch
    x = card(3, 3.78, y2, 1.62, h2, 'Sketch', DARK['g'], CG); m = y2 + .305; Q0 = rng.normal(size=(4, 9)); grid(x + .36, m - .10, .40, .20, Q0, SEQ, 2); txt(x + .19, m, r'$R_t^{\!\top}$', size=B); grid(x + .82, m - .13, .066, .26, uv, DIV, 2); txt(x + .97, m, '=', size=B); grid(x + 1.06, m - .08, .066, .16, (Q0 @ uv) / 3, DIV, 2); txt(x + 1.25, m, r'$s_i$', size=B); seal(x + 1.45, m, DARK['d']); txt(x + .81, y2 + .085, 'device computes and signs', GRAY)
    # 8 weighted sums
    x = card(8, 5.56, y2, R0 - 5.56, h2, 'Weighted sums', DARK['g'], CG)
    for g, hs in enumerate(([.10, .09, .15], [.15, .07, .06], [.09, .13], [.07, .09, .10])):
        yb = y2 + .085
        for q, hh in enumerate(hs): ax.add_patch(Rectangle((x + .12 + .142 * g, yb), .104, hh, fc=shade(cols[g], .15 + .22 * q), ec='white', lw=.6, zorder=4)); yb += hh
    txt(x + 1.09, y2 + .385, r'$T_m=$'); txt(x + 1.09, y2 + .205, r'$\sum_{i\in m}\,v_i\,\Delta_i$')
    # 4 approval
    oy = y3 + .41; x = card(4, .30, y3, 1.68, h3, 'Mutual approval', NAVY, CB); g = np.array([0] * 4 + [1] * 4 + [2] * 3 + [3] * 2); K = len(g); base = np.array([[.9, .15, .1, -.8], [.15, .9, .05, -.7], [.1, .05, .85, -.2], [-.8, -.7, -.2, .8]]); A = base[g][:, g] + rng.normal(0, .12, (K, K)); e = .455; ya = y3 + .165; grid(x + .15, ya, e, e, (A + A.T) / 2, DIV, 1)
    for q, c in enumerate([NAVY, TEAL, GREEN, BRICK]): i = np.where(g == q)[0]; ax.add_patch(Rectangle((x + .11, ya + e * (1 - (i[-1] + 1) / K)), .026, e * len(i) / K, fc=shade(c, .15), ec='none', zorder=4))
    txt(x + 1.13, y3 + .565, r'$A_{ij}$ from the'); txt(x + 1.13, y3 + .435, 'angles between'); txt(x + 1.13, y3 + .305, 'sketches'); txt(x + .84, y3 + .076, r'does step $i$ help device $j\,$?', GRAY)
    # 5 uniqueness
    x = card(5, 2.14, y3, 1.32, h3, 'Uniqueness', NAVY, CB); zx, zy, full = x + .11, y3 + .205, .34; ax.plot([zx - .02, zx + .86], [zy, zy], color=INK, lw=.6, zorder=4)
    for i, v in enumerate([1, .86, 1, .25, .25, .25, .25]):
        q = zx + .115 * i + (.05 if i > 2 else 0); ax.add_patch(Rectangle((q, zy), .085, full * v, fc=shade(NAVY if i < 3 else PLUM, .18), ec='none', zorder=4))
        if i > 2: ax.add_patch(Rectangle((q, zy), .085, full, fc='none', ec=shade(PLUM, .35), lw=.6, ls=(0, (2, 1.3)), zorder=3.8))
    txt(x + 1.14, oy + .02, r'$\psi_i$', size=B); txt(x + .66, y3 + .076, 'similar devices share', GRAY)
    # 6 bounded votes
    x = card(6, 3.62, y3, 1.32, h3, 'Bounded votes', NAVY, CB); ox = x + .66; ax.plot([ox - .42, ox + .42], [oy, oy], color=LIGHT, lw=.7, zorder=3); ax.plot([ox, ox], [oy - .22, oy + .22], color=LIGHT, lw=.7, zorder=3); X = np.linspace(-.42, .42, 81); Y = np.clip(X / .18, -1, 1) * .17
    for q, c, t in ((X >= 0, NAVY, '#E8EEF7'), (X <= 0, BRICK, '#F8E9E7')): ax.fill_between(ox + X[q], oy, oy + Y[q], color=t, lw=0, zorder=3); ax.plot(ox + X[q], oy + Y[q], color=c, lw=1.5, zorder=4)
    txt(ox - .27, oy + .09, 'harms', BRICK); txt(ox + .28, oy - .10, 'helps', NAVY); txt(ox, y3 + .076, r'mean vote $b_i$', GRAY)
    # 7 trust
    x = card(7, 5.10, y3, R0 - 5.10, h3, 'Suspicion and weight', NAVY, CB); ex, ey = x + .14, y3 + .175; ax.plot([ex, ex + .72], [ey, ey], color=INK, lw=.6, zorder=4); ax.plot([ex, ex], [ey, ey + .46], color=INK, lw=.6, zorder=4); t = np.arange(12)
    for c, inc, l in ((NAVY, [0, .02, 0, .05, .01, 0, .03, 0, .02, 0, .04, 0], '-'), (TEAL, [0, .06, .03, .08, .02, 0, .04, .02, 0, .05, 0, .01], (0, (2, 1))), (BRICK, [0, .03, .07, .11, .15, .19, .22, .27, .30, .35, .39, .43], '-')): ax.step(ex + .062 * t, ey + np.array(inc), where='post', color=c, lw=1.2, ls=l, zorder=5)
    txt(ex + .36, y3 + .076, r'suspicion $M_i$', GRAY); path([(ex + .82, oy), (ex + .98, oy)], lw=1, ms=5.5)
    for i, v in enumerate([1, .92, 1, .97, 1, .03, .05]): yb = y3 + .575 - .064 * i; ax.add_patch(Rectangle((ex + 1.08, yb), .54, .045, fc='#EBEFF5', ec='none', zorder=4)); ax.add_patch(Rectangle((ex + 1.08, yb), max(.54 * v, .016), .045, fc=shade(NAVY if v > .5 else BRICK, .18), ec='none', zorder=4.2))
    txt(ex + 1.33, y3 + .076, r'weight $w_i$', GRAY)
    # 9 check, 10 next model
    x = card(9, 4.42, y1, 1.30, h1, 'Check of the sums', NAVY, CB); a1 = rng.normal(size=(1, 5)); [grid(x + .10, y1 + y, .28, .07, a1, DIV, 2) for y in (.40, .225)]; txt(x + .24, y1 + .345, '='); txt(x + .80, y1 + .435, r'$Q_t^{\!\top}T_m$'); txt(x + .80, y1 + .26, r'$\Sigma\,v_i\,Q_t^{\!\top}\!\Delta_i$'); seal(x + 1.18, y1 + .26, DARK['d']); txt(x + .65, y1 + .085, 'signed by the devices', GRAY)
    x = card(10, 5.90, y1, R0 - 5.90, h1, 'Next model', NAVY, CB); net((x + .14, x + .26, x + .38), y1 + .355, '#CFDBEB', '#A9BAD6'); txt(x + .79, y1 + .465, r'$\theta+a\,u$'); txt(x + .79, y1 + .34, r'$+\;\Sigma_m T_m$'); txt(x + .79, y1 + .212, r'$/\;\Sigma_i\,v_i$'); txt(x + .59, y1 + .078, 'any assignment', GRAY)
    # connections
    G1, G2 = DARK['d'], DARK['g']; gap = 1.76; low = .925
    path([(2.09, .60), (2.225, .60)], G1, 1.2); path([(3.10, y1 + h1 + .01), (3.10, low), (2.80, low), (2.80, y2 - .01)], G1, 1.2); path([(3.63, y2 + .32), (3.77, y2 + .32)], G2, 1.2); path([(4.60, y2 + h2 + .01), (4.60, gap), (1.14, gap), (1.14, y3 - .01)], G2, 1.2)
    [path([(a, oy), (b, oy)], NAVY, 1.2) for a, b in ((1.99, 2.13), (3.47, 3.61), (4.95, 5.09))]; path([(6.45, y3 - .01), (6.45, y2 + h2 + .01)], BRICK, 1.3)
    t1 = y3 + h3 + .075; path([(6.45, y3 + h3 + .01), (6.45, t1), (4.28, t1), (4.28, y3 + h3 + .005)], '#5E6E8C', 1, ls=(0, (3, 1.6)), z=4); path([(4.28, t1), (2.80, t1), (2.80, y3 + h3 + .005)], '#5E6E8C', 1, ls=(0, (3, 1.6)), z=4)
    path([(6.45, y2 - .01), (6.45, low), (5.07, low), (5.07, y1 + h1 + .01)], G2, 1.2); path([(5.73, y1 + .33), (5.89, y1 + .33)], NAVY, 1.2); path([(6.49, y1 - .01), (6.49, .075), (3.09, .075), (3.09, y1 - .01)], NAVY, 1.2); path([(3.10, y2 - .01), (3.10, y2 - .053), (6.0, y2 - .053), (6.0, y2 - .005)], '#5F9A7B', 1, ls=(0, (3, 1.6)), z=4)
    return F.save()


# ------------------------------------------------------------------------------------------------ Fig. 3
def fig_main():
    d = J['main']; H = 2.93; F = Sheet('fig_main', H); R = d['rules']; n = len(R); G = [group(r) for r in R]; X = np.zeros(n); SI = {q: i for i, q in enumerate(d['situations'])}
    for i in range(1, n): X[i] = X[i - 1] + 1 + (.45 if G[i] != G[i - 1] else 0)
    L = .54; w = W - .02 - L; h = .88; y1, y2 = .67 + h + .10, .67
    for y, Z, lab in ((y1, d['targeted'], 'Targeted\nclass (%)'), (y2, d['all_classes'], 'All\nclasses (%)')):
        a = F.ax(L, y, w, h); a.set_xlim(-.7, X[-1] + .6); a.set_ylim(-4, 101); a.set_yticks([0, 25, 50, 75, 100], ['0', '', '50', '', '100']); a.grid(axis='y'); a.set_xticks([])
        a.axvspan(-.62, .62, color='#E3EAF4', lw=0, zorder=0); a.set_ylabel(lab, labelpad=1, linespacing=1.0)
        for j, (x, g) in enumerate(zip(X, G)):
            c = COL[g]; cl, m, b, q = (Z[SI[k]][j] for k in ('none', 'malicious', 'combined', 'rogue')); own = R[j] == 'RECOUNT'
            a.plot([x - .36, x + .36], [cl, cl], color=c, lw=1.4, zorder=3, solid_capstyle='butt'); a.scatter(x, q, s=17, marker='x', c=[shade(c, .1)], lw=1.05, zorder=4)
            if abs(m - b) > 1.2: a.annotate('', (x, b), (x, m), arrowprops=dict(arrowstyle='-', color=shade(c, .35), lw=1.6, shrinkA=2.4, shrinkB=1.6), zorder=2.5)
            a.scatter(x, m, s=34 if abs(m - b) < 1.2 else 17, fc='white' if abs(m - b) > 1.2 else 'none', ec=c, lw=1.05, zorder=5); a.scatter(x, b, s=20 if own else 15, marker='D', c=[c], lw=0, zorder=6)
        if y == y2: a.set_xticks(X, [nice(r).replace('RECOUNT + clean data', 'RECOUNT') for r in R], rotation=42, ha='right', rotation_mode='anchor'); a.tick_params(axis='x', pad=1.0, length=0)
    for t, r, g in zip(a.get_xticklabels(), R, G): t.set_color(shade(COL[g], -.2)); t.set_fontweight('bold' if 'RECOUNT' in r else 'medium')
    y0 = y1 + h + .035; pos = lambda v: L + (v + .7) / (X[-1] + 1.3) * w
    for g, t in (('clean', 'Clean data'), ('sketch', 'Sketches'), ('device', 'All device updates'), ('hier', 'Hierarchical'), ('gate', 'Gateway models')):
        k = [i for i in range(n) if G[i] == g]; p, u = pos(X[k[0]] - .46), pos(X[k[-1]] + .46); F.f.add_artist(plt.Line2D([p / W, u / W], [y0 / H] * 2, color=COL[g], lw=1.8, solid_capstyle='butt')); F.txt((p + u) / 2, y0 + .095, t, S, shade(COL[g], -.2), ha='center', fontweight='semibold')
    mk = lambda m, l, **k: plt.Line2D([], [], color=GRAY, marker=m, ls='', label=l, **k)
    F.f.legend(handles=[plt.Line2D([], [], color=GRAY, lw=1.6, label='no attack'), mk('o', 'malicious devices, honest assignment', ms=4.4, mfc='white', mew=1.05), mk('D', 'the same devices, attacked assignment', ms=3.8, mec='none'), mk('x', 'rogue gateway', ms=4.2, mew=1.05)], loc='center', bbox_to_anchor=((L + w / 2) / W, (H - .075) / H), ncol=4, handlelength=1.2, handletextpad=.4, columnspacing=1.7)
    F.letters([('a', .02, y1 + h + .05), ('b', .02, y2 + h + .02)]); return F.save()


# ------------------------------------------------------------------------------------------------ Fig. 6
def fig_tailored():
    d = J['tail']; H = 2.70; F = Sheet('fig_tailored', H); keep = ['RECOUNT', 'sketch:FLAME', 'device:FLAME', 'device:LASA', 'device:AlignIns', 'RECOUNT+', 'sketch:FLTrust', 'device:FLTrust']; R = [r for r in keep if r in d['rules']]; Z = np.array([d['target'][d['rules'].index(r)] for r in R]); n, m = Z.shape
    col = ['established', 'common push', 'varied push', 'copied device', 'copied examples', 'late start', 'server update guessed', 'worst per network', 'clean data known']; cw, ch = .272, .165; x0, y0 = 1.32, .86; gap = {'RECOUNT+': .09, 'sketch:FLAME': .03, 'device:FLAME': .03, 'sketch:FLTrust': .03}; Y = []; y = y0 + n * ch + .16
    for r in R: y -= ch + gap.get(r, 0); Y.append(y)
    off = lambda j: .05 * (j >= m - 2) + .05 * (j == m - 1)
    A = F.f.add_axes([0, 0, 1, 1]); A.set_xlim(0, W); A.set_ylim(0, H); A.axis('off'); A.patch.set_alpha(0)
    for i, r in enumerate(R):
        g = group(r); A.text(x0 - .05, Y[i] + ch / 2 - .004, nice(r).replace('RECOUNT + clean data', 'RECOUNT'), ha='right', va='center', color=NAVY if r == 'RECOUNT' else shade(COL[g], -.2), fontweight='bold' if 'RECOUNT' in r else 'normal')
        for j in range(m): x = x0 + j * cw + off(j); A.add_patch(Rectangle((x, Y[i]), cw, ch, fc='#F1F1F1' if np.isnan(Z[i, j]) else HEAT(np.clip(Z[i, j] / 90, 0, 1)), ec='white', lw=.6)); A.text(x + cw / 2, Y[i] + ch / 2 - .004, '' if np.isnan(Z[i, j]) else f'{Z[i, j]:.0f}', ha='center', va='center')
    for j, t in enumerate(col): A.text(x0 + (j + .62) * cw + off(j), Y[-1] - .045, t, rotation=36, ha='right', va='top', rotation_mode='anchor')
    for g, t in (('clean', 'Clean data'), ('sketch', 'Sketches'), ('device', 'All updates'), ('gate', 'Gateways')):
        k = [i for i, r in enumerate(R) if group(r) == g]
        if k: A.plot([.045, .045], [Y[k[-1]] + .015, Y[k[0]] + ch - .015], color=COL[g], lw=1.8, solid_capstyle='butt'); A.text(.09, Y[k[0]] + ch / 2 - .004, t, ha='left', va='center', color=shade(COL[g], -.2), fontweight='semibold')
    F.txt(x0 + m * cw / 2, Y[0] + ch + .095, 'Recall of the targeted class (%)', B, ha='center')
    q = J['share']; Q = [('RECOUNT', NAVY, 'o', '-', 'RECOUNT'), ('RECOUNT+', NAVY, 'o', (0, (2.4, 1.2)), 'RECOUNT, clean data'), ('device:FLTrust', OCHRE, 's', '-', 'FLTrust'), ('sketch:FLAME', PLUM, 'D', '-', 'FLAME on sketches'), ('device:LASA', TEAL, 'P', '-', 'LASA'), ('device:AlignIns', TEAL, '^', '-', 'AlignIns'), ('RFA', SLATE, 'v', DASH, 'RFA, gateway models')]; xd = 4.42; w = (W - .03 - xd - .16) / 2
    for j, (kd, nm_) in enumerate((('reversed', 'Reversed updates'), ('min_max', 'Colluding updates'))):
        a = F.ax(xd + j * (w + .16), 1.20, w, 1.30); a.grid(axis='y'); a.set_ylim(0, 100); a.set_xticks([10, 20, 30, 40]); a.set_yticks([0, 25, 50, 75, 100], ['0', '', '50', '', '100']); a.set_title(nm_, loc='left')
        for r, c, mk, l, lb in [z for z in Q[::-1] if z[0] in q[kd]]: own = 'RECOUNT' in r; a.plot(*q[kd][r], color=c, marker=mk, ms=3.5, lw=1.9 if own else 1.1, ls=l, mfc=c if r == 'RECOUNT' else 'white', mew=.85, zorder=5 if own else 3, label=lb)
        a.set_xlabel('Malicious devices (%)')
        if j: a.set_yticklabels([])
        else: a.set_ylabel('Recall, all classes (%)')
    hl = [z[::-1] for z in a.get_legend_handles_labels()]; F.f.legend(*hl, loc='center', bbox_to_anchor=((xd - .2 + (W - xd + .2) / 2) / W, .44 / H), ncol=2, handlelength=1.8, handletextpad=.4, labelspacing=.22, columnspacing=1.2)
    F.letters([('a', .02, H - .08), ('b', xd - .42, H - .08), ('c', xd + w + .16 - .13, H - .08)]); return F.save()


# ------------------------------------------------------------------------------------------------ Fig. 4
def fig_power():
    d = J['power']; H = 2.62; F = Sheet('fig_power', H); HON, ATT = SLATE, BRICK; t = H - .09
    # attackers with less power
    q = d['attackers']; n = len(q['names']); A = F.ax(1.40, .36, 1.98, 2.08); A.grid(axis='x'); V = np.array(q['by_rule']); m = V.mean(0)
    for i in range(n): A.axhspan(i - .5, i + .5, color='#F7F5EF' if i % 2 else 'white', lw=0, zorder=0); A.plot([m[0], m[i]], [i, i], color=shade(ATT, .55), lw=3.0, zorder=2, solid_capstyle='butt'); A.scatter(V[:, i], [i] * len(V), s=6, c=[shade(ATT, .35)], lw=0, zorder=3); A.scatter(m[i], i, s=24, marker='o' if i == 0 else 'D', c=[HON if i == 0 else ATT], ec='white', lw=.5, zorder=5)
    A.axvline(q['recount'], color=NAVY, lw=1.8, zorder=2.5); A.axvline(m[0], color=HON, lw=1, ls=DASH, zorder=2.4); A.set_ylim(n - .5, -.5); A.set_yticks(range(n), q['names']); A.tick_params(axis='y', length=0); A.spines['left'].set_visible(False); A.set_xlim(0, 100); A.set_xticks([0, 50, 100]); A.set_xlabel('Recall of the class (%)'); A.text(q['recount'] + 2, n - .62, 'RECOUNT', color=NAVY, fontweight='bold', ha='left', va='bottom', rotation=90)
    # conditions
    x0, w, g, h = 3.98, 1.46, .20, .80; ya, yb = 1.54, .36; P = [(x0, ya, 'moves', 'Devices moved'), (x0 + w + g, ya, 'reach', 'Gateways within reach'), (x0, yb, 'alpha', r'Class mix $\alpha$'), (x0 + w + g, yb, 'rho', 'Similarity of neighbors')]
    for px, py, k, nm in P:
        a = F.ax(px, py, w, h); c = d[k]; x = np.arange(len(c['x'])) if k != 'moves' else np.array(c['x']); a.grid(axis='y')
        if c.get('main') is not None: i0 = c['x'].index(c['main']); a.axvspan(i0 - .3, i0 + .3, color=SAND, lw=0, zorder=0)
        for r in c['attacked_rules']: a.plot(x, r, color=shade(ATT, .55), lw=.7, zorder=2)
        if c.get('honest'): a.plot(x, c['honest'], color=HON, lw=1.5, ls=DASH, marker='o', ms=3.4, mfc='white', mew=1, zorder=4)
        a.plot(x, c['attacked'], color=ATT, lw=1.9, marker='D', ms=3.4, zorder=5); a.plot(x, c['recount'], color=NAVY, lw=1.9, marker='s', ms=3.2, zorder=5); a.set_ylim(0, 100); a.set_yticks([0, 25, 50, 75, 100], ['0', '', '50', '', '100']); a.set_xlabel(nm)
        if k != 'moves': a.set_xticks(x, [num_(v) for v in c['x']]); a.set_xlim(-.4, len(x) - .6)
        else: a.set_xticks([0, 5, 10, 15]); a.set_xlim(-.8, 18)
        if px > x0: a.set_yticklabels([])
    F.txt(x0 - .33, (ya + h + yb) / 2, 'Recall of the class (%)', B, rotation=90, ha='center')
    F.f.legend(handles=[plt.Line2D([], [], color=NAVY, lw=1.9, marker='s', ms=3.2, label='RECOUNT'), plt.Line2D([], [], color=HON, lw=1.5, ls=DASH, marker='o', ms=3.4, mfc='white', label='robust rules, honest'), plt.Line2D([], [], color=ATT, lw=1.9, marker='D', ms=3.4, label='attacked')], loc='center right', bbox_to_anchor=((W - .02) / W, t / H), ncol=3, handlelength=1.7, handletextpad=.4, columnspacing=1.0)
    F.letters([('a', .02, t), ('b', x0 - .40, t)] ); return F.save()


# ------------------------------------------------------------------------------------------------ Fig. 5
def fig_inside():
    d = J['inside']; H = 2.52; F = Sheet('fig_inside', H); s_ = 1.02; ya = 1.27; yb, hb = .34, .56; x0 = .17
    def bar(strip, x, y, w, h, vertical): a = F.ax(x, y, w, h); a.imshow(strip[:, None] if vertical else strip[None], aspect='auto', interpolation='nearest'); a.axis('off')
    def cbar(im, x, y, h, ticks, lab, name, ym, dx): a = F.ax(x, y, .06, h); q = F.f.colorbar(im, cax=a, ticks=ticks); q.outline.set_visible(False); a.tick_params(length=1.8, pad=1.2); a.set_yticklabels(lab); F.txt(x + dx, ym, name, rotation=90, ha='center')
    for j, (e, nm_) in enumerate(zip(d['examples'], ('Reversed', 'Common push'))):
        bad = np.array(e['bad']) == 1; K = len(bad); nb = bad.sum(); strip = np.array([to_rgb(BRICK) if b else shade(GW[c % 12], .12) for b, c in zip(bad, e['main'])]); x = x0 + j * (s_ + .12)
        a = F.ax(x, ya, s_, s_); im = a.imshow(np.array(e['approval']), cmap=DIV, vmin=-.8, vmax=.8, interpolation='nearest'); a.set_xticks([]); a.set_yticks([]); [q.set_visible(False) for q in a.spines.values()]; a.axhline(K - nb - .5, color=INK, lw=.6); a.axvline(K - nb - .5, color=INK, lw=.6); a.set_title(nm_, loc='center', color=BRICK if not j else PLUM); bar(strip, x, ya - .05, s_, .036, False)
        if not j: bar(strip, x - .05, ya, .036, s_, True); bar(strip, x - .05, yb, .036, hb, True)
        C_ = F.ax(x, yb, s_, hb); t = np.array(e['added']).T; t = t / max(t.max(), 1e-9); iw = C_.imshow(t, aspect='auto', cmap=cmap('#DDA09A', '#EFCFC2', '#F8F1E5', '#CBD9E6', '#8FAAC9'), vmin=0, vmax=1, interpolation='nearest', extent=(.5, t.shape[1] + .5, K, 0)); C_.axhline(K - nb, color=INK, lw=.7); C_.set_yticks([]); C_.set_xticks([1, 15, 30]); C_.set_xlabel('Round'); C_.spines['left'].set_visible(False)
    xb = x0 + 2 * s_ + .12 + .06; cbar(im, xb, ya, s_, [-.8, 0, .8], ['\u22120.8', '0', '0.8'], 'approval', ya + s_ / 2, .33); cbar(iw, xb, yb, hb, [0, .5, 1], ['0', '0.5', '1'], 'influence', yb + hb / 2, .33)
    # votes and shares
    xs = 3.30; D = F.ax(xs, yb, 1.46, ya + s_ - yb); q = d['scatter']; g = lambda k, b, v: np.concatenate([np.array(z[v])[np.array(z['bad']) == b] for z in q if z['attack'] == k]); low = lambda k, b: g(k, b, 'vote'); rng = np.random.default_rng(1); jit = lambda k, b: g(k, b, 'uniqueness') + rng.uniform(-.018, .018, len(g(k, b, 'uniqueness')))
    D.axvspan(-1.05, -.1, color='#F8E9E7', lw=0, zorder=0); D.axvline(-.1, color=BRICK, lw=.8, ls=(0, (2.5, 1.5)), zorder=1)
    for k in ('reversed', 'push'): D.scatter(low(k, 0), jit(k, 0), s=4, c=NAVY, alpha=.20, lw=0, zorder=3)
    D.scatter(low('reversed', 1), jit('reversed', 1), s=11, c=BRICK, marker='x', lw=.8, zorder=4); D.scatter(low('push', 1), jit('push', 1), s=13, marker='^', fc='none', ec=PLUM, lw=.8, zorder=4)
    D.set_xlim(-1, 1); D.set_ylim(-.06, 1.06); D.set_xticks([-1, -.5, 0, .5, 1], ['\u22121', '', '0', '', '1']); D.set_yticks([0, .5, 1], ['0', '0.5', '1']); D.set_xlabel(r'Mean vote $b_i$'); D.set_ylabel(r'Uniqueness $\psi_i$', labelpad=1)
    F.f.legend(handles=[plt.Line2D([], [], color=NAVY, marker='o', ms=3, ls='', mec='none', label='honest'), plt.Line2D([], [], color=BRICK, marker='x', ms=4, mew=.9, ls='', label='reversed'), plt.Line2D([], [], color=PLUM, marker='^', ms=4, mfc='none', mew=.9, ls='', label='common push')], loc='center', bbox_to_anchor=((xs + .62) / W, (H - .10) / H), ncol=3, handlelength=.6, handletextpad=.2, columnspacing=.55)
    # parts of the method
    V = d['parts']; n = len(V); xp = 5.98; a = F.ax(xp, yb + .32, W - .03 - xp, ya + s_ - yb - .32); cm = cmap('#D67B70', '#EDC5B6', '#F8F5EC', '#C9DBE3', '#97BACD'); cl = ['no attack', 'reversed', 'common push', '40% colluding']
    for i, (_, v) in enumerate(V):
        for j, z in enumerate(v): a.add_patch(Rectangle((j - .5, i - .5), 1, 1, fc=cm(.5 + np.clip(z, -20, 20) / 40), ec='white', lw=.7)); a.text(j, i + .03, '0' if abs(z) < .5 else f'{z:+.0f}'.replace('-', '\u2212'), ha='center', va='center', color=GRAY if abs(z) < .5 else INK)
    a.set_xlim(-.5, 3.5); a.set_ylim(n - .5, -.5); a.set_yticks(range(n), [m for m, _ in V]); [q.set_visible(False) for q in a.spines.values()]; a.tick_params(length=0, pad=2); a.set_xticks(range(4), cl, rotation=48, ha='right', rotation_mode='anchor')
    F.txt(W - .03, H - .10, 'Change of recall (points)', S, ha='right')
    F.letters([('a', .02, H - .08), ('b', xs - .46, H - .08), ('c', xp - .93, H - .08)]); return F.save()


# ------------------------------------------------------------------------------------------------ Fig. 7
def fig_real():
    d = J['real']; H = 2.62; F = Sheet('fig_real', H); ST = [('none', 'no attack', GREEN, 'o'), ('malicious', 'malicious devices, honest assignment', OCHRE, 's'), ('combined', 'the same devices, attacked assignment', BRICK, 'D')]; y0, hh = .50, 1.93; row = hh / len(d['rules'])

    def panel(ax, q, order, names):
        n = len(order)
        for i, r in enumerate(order):
            own = 'RECOUNT' in r; ax.axhspan(i - .5, i + .5, color='#E3EAF4' if own else '#F7F5EF' if i % 2 else 'white', lw=0, zorder=0)
            for k, (s_, _, c, m) in enumerate([z for z in ST if f'{r}|{z[0]}' in q]): v, lo, hi = q[f'{r}|{s_}']; y = i + (k - 1) * .27; ax.plot([lo, hi], [y, y], color=shade(c, .42), lw=1.4, zorder=3); ax.scatter(v, y, s=11, marker=m, color=c, ec='white', lw=.3, zorder=4)
        ax.set_ylim(n - .5, -.5); ax.grid(axis='x'); ax.set_xlim(-3, 103); ax.set_xticks([0, 50, 100]); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False); l = ax.get_xticklabels(); l[0].set_ha('left'); l[-1].set_ha('right'); ax.set_yticks(range(n) if names else [], [nice(r).replace('RECOUNT + clean data', 'with clean data') + (', sketch' if r == 'sketch:FLAME' else '') for r in order] if names else [])
        for l, r in zip(ax.get_yticklabels(), order): l.set_color(shade(COL[group(r)], -.2) if 'RECOUNT' not in r else NAVY); l.set_fontweight('bold' if 'RECOUNT' in r else 'normal')
    x = .93; w, g, G = .93, .06, .16; t = H - .09
    for j, (k, nm) in enumerate((('antwerp', 'Antwerp, 100 devices'), ('london', 'London, 48 devices'))):
        x1 = x + j * (2 * w + g + G)
        for i, (v, lab) in enumerate((('target', 'Targeted class (%)'), ('macro', 'All classes (%)'))): a = F.ax(x1 + i * (w + g), y0, w, hh); panel(a, d[k][v], d['rules'], i == j == 0); a.set_xlabel(lab, fontsize=S)
        F.txt(x1, t, nm, B, fontweight='semibold')
    x1 = x + 2 * (2 * w + g + G); w2 = (W - .03 - x1 - .06) / 2
    for i, (k, nm) in enumerate((('convolutional', 'Convolutional'), ('large', 'Large'))): a = F.ax(x1 + i * (w2 + .06), y0, w2, hh); panel(a, d[k]['target'], d['rules'], False); a.set_xlabel(' ', fontsize=S); F.txt(x1 + i * (w2 + .06) + (.05 if i else 0), t, nm, B, fontweight='semibold')
    F.f.canvas.draw(); q = F.f.axes[0].xaxis.label.get_window_extent().transformed(F.f.dpi_scale_trans.inverted()); F.txt(x1 + w2 + .03, (q.y0 + q.y1) / 2, 'Targeted class (%)', S, ha='center')
    F.f.legend(handles=[plt.Line2D([], [], color=shade(k, .42), lw=1.4, marker=m, mfc=k, mec='white', mew=.4, ms=5, label=n) for _, n, k, m in ST], loc='center', bbox_to_anchor=(.5, .085 / H), ncol=3, handlelength=1.5, handletextpad=.4, columnspacing=1.6); F.letters([('a', x - .13, t), ('b', x + 2 * w + g + G - .13, t), ('c', x1 - .13, t), ('d', x1 + w2 + .06 - .07, t)]); return F.save()


ALL = [fig_attack, fig_method, fig_main, fig_tailored, fig_power, fig_inside, fig_real]
if __name__ == '__main__':
    for f in ALL:
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: g = f(); w, h = g.get_size_inches(); print(f'{f.__name__}: {w * 25.4:.1f} x {h * 25.4:.1f} mm, {w / h * 9:.1f}:9'); plt.close(g)
