# Choose the head pin for each fist lever freely (pin rides in a groove = its own path in the fist frame, so the motion is unchanged):
# the lever (elbow -> groove) must stay inside the region always hidden behind head/collar/fists, and the two levers must not touch.
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
R = pickle.load(open('/home/claude/drive/fistlev.pkl', 'rb'))
def to_body(b, i, g):
    P = POSE5[b][i]; return affinity.rotate(affinity.translate(g, -P[0], -P[1]), -P[2], origin=(0, 0))
headskin_h = None
for i in range(N):
    h = to_body('head', i, tf(G6['SKIN']['head'], MM['head'][i])); headskin_h = h if headskin_h is None else headskin_h.intersection(h)
GW, WALL, WEB = 2.3, 1.8, 1.6       # groove width, wall, half web width
cands = {}
for s in ('L', 'R'):
    b = 'fist' + s; H = R[s]['H']; el = R[s]['el']
    Hs = H.buffer(-WEB)
    pcs = list(getattr(Hs, 'geoms', [Hs])); elpc = [q for q in pcs if q.distance(Point(el)) < 3.5]
    x0, y0, x1, y1 = headskin_h.bounds
    best = []
    for gx in np.arange(x0, x1, 1.5):
        for gy in np.arange(y0, y1, 1.5):
            G = np.array([gx, gy])
            if not headskin_h.buffer(-3).contains(Point(G)): continue
            gr = V5.path_in(b, 'head', G)
            ls = LineString(gr); band = ls.buffer(GW / 2 + WALL)
            if band.difference(H).area > 0.5: continue
            if not elpc or not any(q.buffer(0.01).intersects(ls.buffer(GW / 2)) for q in elpc): continue
            rv = gr - el; tg = np.gradient(gr, axis=0)
            c = np.abs((rv * tg).sum(1)) / (np.linalg.norm(rv, axis=1) * np.linalg.norm(tg, axis=1) + 1e-9)
            torque = 1 - c.mean()       # 1 = groove across the radius (good drive), 0 = along the radius
            span = np.linalg.norm(gr.mean(0) - el)
            best.append((ls.length, span, torque, G))
    best = [x for x in best if x[2] > 0.5 and x[1] > 6]
    best.sort(key=lambda x: (x[0] + 0.3 * x[1]))
    cands[s] = best[:60]
    print('fist %s: %d usable pins; best: groove %.1f mm, span %.1f mm, drive %.2f, G %s' % (s, len(best), *best[0][:3], np.round(best[0][3], 1)) if best else 'fist %s: none' % s)
pickle.dump({'cands': cands, 'headskin_h': headskin_h}, open('/home/claude/drive/fistpin.pkl', 'wb'))
