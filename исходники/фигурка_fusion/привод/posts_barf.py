# Posts for a small front plate of the bar (carries the right-arm groove in front of the right braid)
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
RT = pickle.load(open('/home/claude/drive/route7.pkl', 'rb')); HBb = RT['HB']['bar']
def to_body(b, i, g):
    P = POSE5[b][i]; return affinity.rotate(affinity.translate(g, -P[0], -P[1]), -P[2], origin=(0, 0))
def wext(k, i): return V5.wgeom(RT['R'][k]['shape'], POSE5[RT['R'][k]['body']][i])
KP = V5.KP
PANELG = Polygon([(-42, SEAT(-42) - 1.5), (42, SEAT(42) - 1.5), (42, 0), (-42, 0)]).union(unary_union([Point(LEGS[l][1]).buffer(5.0) for l in ('legL', 'legR')]))
gR = V5.path_in('bar', 'armR', P2('aRQ'))
bad = None
for i in range(N):
    g = [wext(c, i) for c in ('torsoB', 'armLB', 'fistLB', 'fistRB', 'car', 'rod', 'nakl', 'braidL', 'braidR', 'lens')]
    g += [wfig(c, i) for c in ('braidL', 'braidR', 'lens', 'legL', 'legR')] + [PANELG]
    g += [V5.wgeom(Point(0, 0).buffer(V5.RGEAR + 1), POSE5['gear'][i]), V5.wgeom(V5.PARTS['cam'].shape, POSE5['gear'][i])]
    b_ = to_body('bar', i, unary_union(g).buffer(1.5 + 1.0)); bad = b_ if bad is None else bad.union(b_)
free = HBb.buffer(-3.0).difference(bad)
print('free area for bar-front posts: %.0f mm2' % free.area, '| groove centre', np.round(gR.mean(0), 1))
x0, y0, x1, y1 = free.bounds
pts = np.array([(x, y) for x in np.arange(x0, x1, 1.0) for y in np.arange(y0, y1, 1.0) if free.contains(Point(x, y))])
c = gR.mean(0); d = np.linalg.norm(pts - c, axis=1)
D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
best = None
for a in np.argsort(d)[:400]:
    for b in np.argsort(d)[:400]:
        if a >= b or D[a, b] < 10: continue
        sc = d[a] + d[b] - 0.3 * min(D[a, b], 20)
        if best is None or sc < best[0]: best = (sc, pts[a], pts[b])
print('barF posts (bar frame):', np.round(best[1], 1), np.round(best[2], 1), 'distance to groove %.1f / %.1f' % (np.linalg.norm(best[1] - c), np.linalg.norm(best[2] - c)))
P7 = json.load(open('/home/claude/drive/posts7.json')); P7['barF'] = [best[1].tolist(), best[2].tolist()]
json.dump(P7, open('/home/claude/drive/posts7.json', 'w'))
