# Leg plates with hidden tongues to the pins, and all figure pin checks, for a given leg geometry
import numpy as np, json, pickle, sys
from shapely.geometry import Point, LineString, Polygon, box
from shapely.ops import unary_union
from shapely import affinity
from motion import *
S = pickle.load(open('/home/claude/fig/sil.pkl', 'rb'))
FLOOR = float(__import__('os').environ.get('FLOOR', -44))
PIN_R, CLR, WALL = 1.0, 0.5, 2.4                       # pin d=2, clearance, plate wall around a hole/slot
def tf(g, M): return affinity.affine_transform(g, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], M[0, 2], M[1, 2]])
def leg_plate(p, hip_t, base, Ms):
    art = S[p]; B16 = leg_frame(hip_t, base, T16a)
    slot = np.array([(np.linalg.inv(Ms[i]) @ np.r_[base, 1])[:2] for i in range(54)])          # base pin path in the leg plate
    hip16 = (T16a @ np.r_[hip_t, 1])[:2]
    slotg = LineString(slot) if np.ptp(slot, 0).max() > 0.01 else Point(slot[0])
    ext = slotg.buffer(PIN_R + 0.15 + WALL)
    y0 = art.bounds[1]; strip = art.intersection(box(-200, y0, 200, y0 + 4))
    tongue = unary_union([ext, strip]).convex_hull
    parts = [art, tongue]
    if art.buffer(-(PIN_R + 0.15 + WALL)).distance(Point(hip16)) > 0:                     # hip pin not deep enough in the art: add a hidden tongue
        hb = Point(hip16).buffer(PIN_R + 0.15 + WALL); top = art.intersection(box(-200, art.bounds[3] - 5, 200, art.bounds[3]))
        parts.append(unary_union([hb, top.intersection(hb.buffer(8))]).convex_hull)
    plate = unary_union(parts).buffer(0)
    return plate, slot, hip16
def check(legs, verbose=True):
    Ms = motions(legs); res = {}
    plates = dict(S); info = {}
    for p in ('legL', 'legR'):
        plate, slot, hip16 = leg_plate(p, *legs[p], Ms[p]); plates[p] = plate; info[p] = (slot, hip16)
    # 1) floor
    for p in ('legL', 'legR'):
        res[p + ' lowest y'] = min(tf(plates[p], Ms[p][i]).bounds[1] for i in range(54))
    # 2) hidden: plate minus art must be behind the seat front (below seat line) or behind the dress, every frame
    for p in ('legL', 'legR'):
        extra = plates[p].difference(S[p].buffer(0.05)); worst = 0
        for i in range(0, 54, 2):
            e = tf(extra, Ms[p][i]); cover = unary_union([Polygon([(-62, FLOOR), (62, FLOOR), (62, SEAT(62) - 0.6), (-62, SEAT(-62) - 0.6)]), tf(S['dress'], Ms['dress'][i]).buffer(-0.6)])
            worst = max(worst, e.difference(cover).area)
        res[p + ' visible extra mm2'] = worst
    # 3) pins through intermediate plates: (name, owner part, other part, pose-16 world point on the owner)
    G4 = json.load(open('/home/claude/legmech/collar_geo4_2.5.json'))['torso_headN']
    pins = [('base L', 'world', 'legL', legs['legL'][1]), ('base R', 'world', 'legR', legs['legR'][1]),
            ('hip L', 'dress', 'legL', info['legL'][1]), ('hip R', 'dress', 'legR', info['legR'][1]),
            ('collar pivot', 'dress', 'collar', G4['pivot']), ('collar pin', 'head', 'collar', G4['pin'])]
    zz = dict(Z); zz['world'] = -1
    for nm, a, b, pt in pins:
        lo, hi = sorted((zz[a], zz[b])); between = [q for q, z in Z.items() if lo < z < hi]
        dmin = 99; who = ''
        for i in range(54):
            M = np.eye(3) if a == 'world' else Ms[a][i]
            w = Point(*(M @ np.r_[pt, 1])[:2])
            for q in between:
                d = tf(plates[q], Ms[q][i]).distance(w) if q not in ('legL', 'legR') else tf(plates[q], Ms[q][i]).distance(w)
                if d < dmin: dmin, who = d, '%s f%d' % (q, i)
        # pin must also be inside both owner plates with wall margin (owner: world=ok)
        res['pin %-12s clear of plates in between (need >= %.1f)' % (nm, PIN_R + CLR)] = (round(dmin, 2), who) if between else 'no layers between'
    if verbose:
        for k, v in res.items(): print('  ', k, ':', v)
    return res, plates, info
if __name__ == '__main__':
    X = json.load(open(sys.argv[1]))
    legs = {'legL': (np.array(X['legLg'][:2]), np.array(X['legLg'][2:4])), 'legR': (np.array(X['legR'][:2]), np.array(X['legR'][2:4]))}
    check(legs)
