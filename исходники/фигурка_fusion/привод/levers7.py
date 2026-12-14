# fist levers: groove = pin sweep (+0.15 clearance), opened at the far end so a spare lever slides on/off the head pin
exec(open('/home/claude/drive/check7.py').read().split('COVER_KINDS =')[0])
from shapely.geometry import LineString
def Dm(p):
    c, s = np.cos(np.radians(p[2])), np.sin(np.radians(p[2])); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1]])
RES = {}
for lv, fist, pn, el in (('04 fistLB', 'fistL', 'fG-L', 'локоть L'), ('13 fistRB', 'fistR', 'fG-R', 'локоть R')):
    q = [q for q in d['pins'] if q['name'] == pn][0]; e = [q for q in d['pins'] if q['name'] == el][0]
    path = np.array([(np.linalg.inv(Dm(d['pose'][fist][i])) @ Dm(d['pose']['head'][i]) @ np.r_[q['pt'], 1])[:2] for i in range(N)])
    g = C[lv]['g']
    u = np.linalg.svd(path - path.mean(0))[2][0]; s = (path - path.mean(0)) @ u
    a, b = path[np.argmin(s)], path[np.argmax(s)]
    if np.hypot(*(a - e['pt'])) > np.hypot(*(b - e['pt'])): a, b = b, a
    w = q['r'] + 0.15
    groove = LineString(path).buffer(w, 24)
    outline = Polygon(max(getattr(g, 'geoms', [g]), key=lambda t: t.area).exterior)
    best = None
    for ang in np.arange(0, 360, 5):
        dv = np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))])
        for L in np.arange(1.0, 15.0, 0.5):
            ln = LineString([b, b + dv * L]).buffer(w, 24)
            if outline.difference(ln.union(groove)).geom_type == 'MultiPolygon' or not outline.buffer(-0.01).contains(Point(*(b + dv * L))):
                break
        else:
            continue
        cutg = g.difference(groove).difference(LineString([b, b + dv * (L + 0.5)]).buffer(w, 24)).buffer(0)
        pcs = [t for t in getattr(cutg, 'geoms', [cutg]) if t.area > 0.5]
        if len(pcs) != 1: continue
        if Point(*e['pt']).distance(LineString([b, b + dv * (L + 0.5)])) < 4: continue
        mw = pcs[0].buffer(-0.6).buffer(0.6)                     # thinnest wall check (1.2 mm)
        if mw.geom_type == 'MultiPolygon' or abs(mw.area - pcs[0].area) > 3.0: continue
        if best is None or L < best[0]: best = (L, ang, pcs[0])
    print(lv, 'opening', None if best is None else (best[0], best[1]), 'area %.0f -> %.0f' % (g.area, best[2].area if best else 0),
          'holes', len(best[2].interiors) if best else None)
    RES[lv] = best[2] if best else None
pickle_out = {k: v for k, v in RES.items()}
import pickle; pickle.dump(pickle_out, open('/home/claude/drive/out7/levers7.pkl', 'wb'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from shapely.plotting import plot_polygon
fig, axs = plt.subplots(1, 2, figsize=(12, 6))
for ax, (k, v) in zip(axs, RES.items()):
    plot_polygon(C[k]['g'], ax=ax, add_points=False, facecolor='#dddddd'); plot_polygon(v, ax=ax, add_points=False, facecolor='#ff8000'); ax.set_aspect('equal'); ax.set_title(k)
plt.savefig('/home/claude/drive/out7/levers.png', dpi=70)
