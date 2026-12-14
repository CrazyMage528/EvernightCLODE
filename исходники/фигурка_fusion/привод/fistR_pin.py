# Right fist lever between dress and head: choose its head pin so that the lever stays hidden and clear of every other pin passing that layer
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
from shapely import contains_xy
from skimage.graph import route_through_array
R = pickle.load(open('/home/claude/drive/fistlev.pkl', 'rb'))
H = R['R']['H']; el = PIN['elR_f']
def to_bodyp(b, i, pt):
    P = POSE5[b][i]; return V5.rot(-np.radians(P[2])) @ (np.asarray(pt) - P[:2])
def sweep(path, r):
    pts = [to_bodyp('fistR', i, path[i]) for i in range(N)]
    return LineString(pts + [pts[0]]).buffer(r, 8)
PIVc = json.load(open('/home/claude/legmech/collar_geo4_2.5.json'))['torso_headN']
pins = [W5('head', P2('hQ')), W5('head', PIN['brL_h']), W5('head', PIN['brR_h']), W5('head', PIN['head_h']), W5('head', P2('fLG')),
        np.array([(MM['head'][i] @ np.r_[PIVc['pin'], 1])[:2] for i in range(N)]), np.array([(MM['dress'][i] @ np.r_[PIVc['pivot'], 1])[:2] for i in range(N)]),
        W5('fistL', PIN['elL_f'])]
K = unary_union([sweep(p, 1.0 + 0.8) for p in pins])
headskin_h = pickle.load(open('/home/claude/drive/fistpin.pkl', 'rb'))['headskin_h']
GW, WALL = 2.3, 1.4
best = []
x0, y0, x1, y1 = headskin_h.bounds
Hf = H.difference(K)
for web in (2.0, 1.5, 1.0):
    Hw = Hf.buffer(-web); pcs = list(getattr(Hw, 'geoms', [Hw]))
    elp = [q for q in pcs if q.distance(Point(el)) < 3.0]
    if not elp or Point(el).buffer(3.0).intersection(K).area > 0.1: continue
    for gx in np.arange(x0, x1, 1.0):
        for gy in np.arange(y0, y1, 1.0):
            G = np.array([gx, gy])
            if not headskin_h.buffer(-3).contains(Point(G)): continue
            gr = V5.path_in('fistR', 'head', G); ls = LineString(gr)
            band = ls.buffer(GW / 2 + WALL)
            if band.difference(Hf).area > 0.3: continue
            if not any(q.intersects(ls) for q in elp): continue
            rv = gr - el; tg = np.gradient(gr, axis=0)
            c = np.abs((rv * tg).sum(1)) / (np.linalg.norm(rv, axis=1) * np.linalg.norm(tg, axis=1) + 1e-9)
            best.append((web, 1 - c.mean(), ls.length, G))
    if [b for b in best if b[0] == web and b[1] > 0.4]: break
best = [b for b in best if b[1] > 0.4]
best.sort(key=lambda b: (-b[0], -b[1], b[2]))
print('candidates', len(best)); print(best[:3])
if best:
    P7 = json.load(open('/home/claude/drive/posts7.json')); P7['fRG'] = best[0][3].tolist(); P7['fRG_web'] = best[0][0]
    json.dump(P7, open('/home/claude/drive/posts7.json', 'w'))
