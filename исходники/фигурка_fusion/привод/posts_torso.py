# New posts dress carrier <-> torso back plate: inside the dress art, behind which nothing else (legs, arms, braids, panel strip) ever passes
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
import json
RT = pickle.load(open('/home/claude/drive/route7.pkl', 'rb')); HBt = RT['HB']['torso']
def to_body(b, i, g):
    P = POSE5[b][i]; return affinity.rotate(affinity.translate(g, -P[0], -P[1]), -P[2], origin=(0, 0))
def wext(k, i): return V5.wgeom(RT['R'][k]['shape'], POSE5[RT['R'][k]['body']][i])
PANELG = Polygon([(-42, SEAT(-42) - 1.5), (42, SEAT(42) - 1.5), (42, 0), (-42, 0)]).union(unary_union([Point(LEGS[l][1]).buffer(5.0) for l in ('legL', 'legR')]))
allow = None; bad = None
for i in range(N):
    a = to_body('torso', i, tf(G6['SKIN']['dress'], MM['dress'][i]).buffer(-2.8)); allow = a if allow is None else allow.intersection(a)
    obst = unary_union([wfig(c, i) for c in ('legL', 'legR', 'lens', 'nakl', 'braidL', 'braidR')] + [wext(c, i) for c in ('nakl', 'braidL', 'braidR', 'lens')] + [PANELG]).buffer(1.5 + 1.0)
    b_ = to_body('torso', i, obst); bad = b_ if bad is None else bad.union(b_)
fixed_pins = [PIN['head_t'], PIN['armL_t'], PIN['armR_t'], np.array([p5['Pbx'], p5['Pby']])]
# hips and collar axle are torso-fixed too (v6 geometry): convert their pose-16 world points into the torso frame
for w in (G6['info']['legL'][2], G6['info']['legR'][2], json.load(open('/home/claude/legmech/collar_geo4_2.5.json'))['torso_headN']['pivot']):
    P = POSE5['torso'][16]; fixed_pins.append(V5.rot(-np.radians(P[2])) @ (np.asarray(w) - P[:2]))
free = allow.intersection(HBt.buffer(-3.0)).difference(bad).difference(unary_union([Point(*q).buffer(7.0) for q in fixed_pins]))
print('free area for torso posts: %.0f mm2' % free.area)
x0, y0, x1, y1 = free.bounds
pts = np.array([(x, y) for x in np.arange(x0, x1, 1.0) for y in np.arange(y0, y1, 1.0) if free.contains(Point(x, y))])
Pb = np.array([p5['Pbx'], p5['Pby']]); K2g = LineString(V5.path_in('torso', 'gear', V5.KP['K2']))
D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
cost = np.array([Point(q).distance(Point(Pb)) + Point(q).distance(K2g) for q in pts])
best = None
for a in range(len(pts)):
    for b in range(a + 1, len(pts)):
        if D[a, b] < 15: continue
        sc = cost[a] + cost[b] - 0.5 * min(D[a, b], 30)
        if best is None or sc < best[0]: best = (sc, pts[a], pts[b])
print('posts (torso frame):', np.round(best[1], 1), np.round(best[2], 1), 'spacing %.1f' % np.linalg.norm(best[1] - best[2]))
P7 = json.load(open('/home/claude/drive/posts7.json')); P7['torso'] = [best[1].tolist(), best[2].tolist()]; json.dump(P7, open('/home/claude/drive/posts7.json', 'w'))
