# Simpler: a pin on the head carrier pointing forward into a blind groove on the back of the fist carrier.
# Works if the pin stays under the fist art in every frame (then the hole in the head plate is always hidden by the fist).
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
def to_body(b, i, g):
    P = POSE5[b][i]; return affinity.rotate(affinity.translate(g, -P[0], -P[1]), -P[2], origin=(0, 0))
GW, WALL = 2.3, 1.4
headskin_h = None
for i in range(N):
    h = to_body('head', i, tf(G6['SKIN']['head'], MM['head'][i])); headskin_h = h if headskin_h is None else headskin_h.intersection(h)
out = {}
for s, el in (('L', 'elL_f'), ('R', 'elR_f')):
    b = 'fist' + s
    fart = to_body(b, 16, tf(G6['SKIN']['fist' + s], MM['fist' + s][16]))      # fist art in the v5 fist frame
    inner = fart.buffer(-(GW / 2 + WALL))
    E = PIN[el]
    res = []
    x0, y0, x1, y1 = headskin_h.bounds
    for gx in np.arange(x0, x1, 0.75):
        for gy in np.arange(y0, y1, 0.75):
            G = np.array([gx, gy])
            if not headskin_h.buffer(-2.0).contains(Point(G)): continue
            gr = V5.path_in(b, 'head', G); ls = LineString(gr)
            if not inner.contains(ls): continue
            if ls.distance(Point(E)) < 1.0 + GW / 2 + 1.5: continue
            rv = gr - E; tg = np.gradient(gr, axis=0)
            c = np.abs((rv * tg).sum(1)) / (np.linalg.norm(rv, axis=1) * np.linalg.norm(tg, axis=1) + 1e-9)
            res.append((1 - c.mean(), ls.length, np.linalg.norm(gr.mean(0) - E), G, gr))
    res.sort(key=lambda r: -(r[0] + 0.02 * r[2]))
    out[s] = res
    if res: print('fist %s: %d pin spots; best drive %.2f (1 = ideal), groove %.1f mm, arm %.1f mm, G %s' % (s, len(res), res[0][0], res[0][1], res[0][2], np.round(res[0][3], 2)))
    else: print('fist %s: none' % s)
pickle.dump(out, open('/home/claude/drive/fistpin_b.pkl', 'wb'))
