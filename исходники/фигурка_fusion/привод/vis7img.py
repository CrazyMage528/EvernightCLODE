import json, numpy as np, sys
exec(open('check7.py').read().split('COVER_KINDS =')[0])
COVER_KINDS = {'leg', 'hair', 'dress', 'white', 'dark', 'box'}
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from shapely.plotting import plot_polygon
fr = [int(a) for a in sys.argv[1:]]
fig, axs = plt.subplots(1, len(fr), figsize=(7 * len(fr), 7))
for ax, i in zip(np.atleast_1d(axs), fr):
    items = sorted([(c['Y'], nm, place(c['g'], d['pose'][c['pose']][i] if c['pose'] else None), c['kind']) for nm, c in C.items()], reverse=True)
    for Y, nm, g, k in items:
        if 'задняя' in nm: continue
        col = {'leg': '#f5d0c8', 'hair': '#efbcd2', 'dress': '#3c373c', 'white': '#f0f0f0', 'dark': '#55505c', 'box': '#d7cdbe', 'wall': '#fafafa', 'frame': '#cfe0ff', 'mech': '#ffb000', 'lever': '#ff6000'}[k]
        if not g.is_empty: plot_polygon(g, ax=ax, add_points=False, facecolor=col, edgecolor='#00000040', linewidth=0.3)
    for nm in ('01 rod', '08 braidR каркас', '02 braidL каркас', '05 car'):
        c = C[nm]; g = place(c['g'], d['pose'][c['pose']][i])
        cov = unary_union([g2 for Y2, nm2, g2, k2 in items if (k2 in COVER_KINDS or 'панель' in nm2) and Y2 < c['Y'] - 0.01])
        v = g.difference(cov)
        if v.area > 0.05: plot_polygon(v.buffer(0.6), ax=ax, add_points=False, facecolor='red', edgecolor='red'); print(i, nm, round(v.area, 1), [round(t, 1) for t in v.bounds])
    ax.set_aspect('equal'); ax.set_xlim(-60, 60); ax.set_ylim(-60, 75); ax.set_title('кадр %d' % i)
plt.tight_layout(); plt.savefig('/home/claude/drive/out7/vis.png', dpi=70)
