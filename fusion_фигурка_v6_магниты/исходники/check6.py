# v6 checks over all 54 frames: hidden carriers and skin holes, same-slot contact, bosses vs foreign plates, magnet spacing.
import numpy as np, json, pickle, sys
sys.path.insert(0, '/home/claude/fig')
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union
from motion import motions, SEAT, Dm
G = pickle.load(open('/home/claude/fig/out6/geo6.pkl', 'rb'))
D = json.load(open('/home/claude/fig/out6/fig6.json'))
X = json.load(open('/home/claude/legmech/legfit2_x.json'))
legs = {'legL': (np.array(X['legLg'][:2]), np.array(X['legLg'][2:4])), 'legR': (np.array(X['legR'][:2]), np.array(X['legR'][2:4]))}
M = motions(legs)
tf = lambda g, m: affinity.affine_transform(g, [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[0, 2], m[1, 2]])
SLOT, CAR, SKIN, MAG, MRP = G['SLOT'], G['CARF'], G['SKIN'], G['MAG'], G['MRP']
S = pickle.load(open('/home/claude/fig/sil.pkl', 'rb'))
P = list(SLOT)
seatz = Polygon([(-80, -70), (80, -70), (80, SEAT(80)), (-80, SEAT(-80))])
# layer regions: (part, role) -> Y range
YR = {}
for p in P:
    YR[(p, 'carrier')] = G['Yc'][p]; YR[(p, 'skin')] = G['Ys'][p]
res = {k: 0.0 for k in ('carrier visible', 'skin hole visible', 'same slot contact')}
worst = {}
bossmin = {}
magmin = {}
for i in range(54):
    C = {p: tf(CAR[p], M[p][i]) for p in P}; K = {p: tf(SKIN[p], M[p][i]) for p in P}
    A = {p: tf(S[p], M[p][i]) for p in P}
    for p in P:
        front = unary_union([K[q] for q in P if SLOT[q] > SLOT[p]] + [seatz])
        v = C[p].difference(K[p].buffer(0.01)).difference(front).area
        if v > res['carrier visible']: res['carrier visible'] = v; worst['carrier visible'] = (p, i)
        hole = A[p].difference(K[p])
        v = hole.difference(front).area
        if v > res['skin hole visible']: res['skin hole visible'] = v; worst['skin hole visible'] = (p, i)
    for a in P:
        for b in P:
            if a < b and SLOT[a] == SLOT[b]:
                v = max(C[a].intersection(C[b]).area, K[a].intersection(K[b]).area)
                if v > res['same slot contact']: res['same slot contact'] = v; worst['same slot contact'] = (a, b, i)
    # bosses: which foreign plates sit in the layers they cross
    for bo in D['bosses']:
        own = bo['comp']; Y0, Y1 = sorted(bo['Y'])
        if own.startswith('-1'):
            c = np.array(bo['pt']); ownp = None
        else:
            ownp = own.split()[1]; c = (Dm(D['pose'][ownp][i]) @ np.r_[bo['pt'], 1])[:2]
        r = bo['r']; sh = bo.get('shoulder')
        for (p, role), (ya, yb) in YR.items():
            if yb <= Y0 or ya >= Y1: continue
            if p == ownp: continue
            name = bo['name']
            intended = (name.startswith('бедро') and p == ('legL' if name.endswith('Л') else 'legR')) or \
                       (name.startswith('основание') and p == ('legL' if name.endswith('Л') else 'legR')) or \
                       (name == 'ось воротника' and p == 'collar' and role == 'carrier') or \
                       (name == 'палец воротника' and p == 'collar' and role == 'carrier')
            if intended: continue
            rr = r
            if sh and not (sh['Y'][1] <= ya or min(sh['Y']) >= yb) and max(sh['Y']) > ya and min(sh['Y']) < yb: rr = sh['r']
            g = C[p] if role == 'carrier' else K[p]
            d = g.distance(Point(c)) - rr
            key = (name, p, role)
            bossmin[key] = min(bossmin.get(key, 99), d)
    # magnets: different parts in the same or neighbouring slots, sideways distance between centres
    W = {p: [(M[p][i] @ np.r_[m, 1])[:2] for m in MAG[p]] for p in P}
    for a in P:
        for b in P:
            if a < b and abs(SLOT[a] - SLOT[b]) <= 1:
                d = min(np.linalg.norm(x - y) for x in W[a] for y in W[b])
                magmin[(a, b)] = min(magmin.get((a, b), 99), d)
# pads vs braids (pads cross slot 0)
padmin = min(tf(CAR[p], M[p][i]).union(tf(SKIN[p], M[p][i])).distance(pd) for i in range(54) for p in ('braidL', 'braidR') for pd in G['pads'])
for k, v in res.items(): print('%-20s worst %.2f mm2  %s' % (k, v, worst.get(k, '')))
print('bosses: smallest gap to a foreign plate in the layers they cross (mm):')
for k, v in sorted(bossmin.items(), key=lambda kv: kv[1])[:8]: print('   %-16s %-7s %-8s %.1f' % (k[0], k[1], k[2], v))
print('panel pads to braids: %.1f mm' % padmin)
mm = sorted(magmin.items(), key=lambda kv: kv[1])
print('magnets of different parts, neighbouring slots, closest centres (mm):', [(a, b, round(v, 1)) for (a, b), v in mm[:5]])
json.dump({'res': res, 'worst': {k: list(v) for k, v in worst.items()}, 'boss_min_gap': min(bossmin.values()), 'pad_to_braids': padmin,
           'magnet_min': mm[0][1]}, open('/home/claude/fig/out6/checks6.json', 'w'), ensure_ascii=False, default=str)
