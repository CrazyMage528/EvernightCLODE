# independent check of out7/fig7.json: what of the mechanism shows from the front, frame by frame
import json, numpy as np
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union
from shapely import affinity
d = json.load(open('/home/claude/drive/out7/fig7.json'))
N = d['N']
def poly(b):
    return unary_union([Polygon(p['ext'], p['holes']) for p in b['polys']]).buffer(0)
def place(g, pose):
    if pose is None: return g
    x, y, a = pose
    return affinity.translate(affinity.rotate(g, a, origin=(0, 0)), x, y)
C = {}
for nm, c in d['comps'].items():
    C[nm] = dict(pose=c['pose'], kind=c['kind'], g=unary_union([poly(b) for b in c['bodies']]), Y=min(b['Y'][0] for b in c['bodies']))
pins = [dict(q, g=Point(*q['pt']).buffer(q['r'], 16)) for q in d['pins']]
COVER_KINDS = {'leg', 'hair', 'dress', 'white', 'dark', 'box'}
res = {}
for i in range(N):
    W = {nm: place(c['g'], d['pose'][c['pose']][i] if c['pose'] else None) for nm, c in C.items()}
    items = [(c['Y'], nm, W[nm], c['kind']) for nm, c in C.items()]
    for q in pins:
        pz = d['pose'][C[q['comp']]['pose']][i] if C[q['comp']]['pose'] else None
        items.append((q['Y'][0], 'штифт ' + q['name'], place(q['g'], pz), 'pin'))
    for Yf, nm, g, kind in items:
        if kind in COVER_KINDS or 'задняя' in nm or 'панель' in nm: continue
        cov = unary_union([g2 for Y2, nm2, g2, k2 in items if (k2 in COVER_KINDS or 'панель' in nm2) and Y2 < Yf - 0.01])
        v = g.difference(cov).area
        if v > 0.05: res.setdefault(nm, []).append((round(v, 1), i))
for nm, v in sorted(res.items(), key=lambda t: -max(t[1])[0]):
    print('%-28s visible in %2d frames, max %.1f mm2 (frame %d)' % (nm, len(v), max(v)[0], max(v)[1]))
