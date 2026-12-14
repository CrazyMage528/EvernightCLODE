# Fist levers between dress and head: hidden region, groove/elbow features, and crossings of the long head pins
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
def to_body(b, i, g):
    P = POSE5[b][i]; return affinity.rotate(affinity.translate(g, -P[0], -P[1]), -P[2], origin=(0, 0))
FG = (P2('fLG') + P2('fRG')) / 2
front3 = [p for p in FIG if G6['SLOT'][p] >= 3]
res = {}
for s, el in (('L', 'elL_f'), ('R', 'elR_f')):
    b = 'fist' + s
    H = None
    for i in range(N):
        cov = unary_union([tf(G6['SKIN'][p], MM[p][i]) for p in front3])
        h = to_body(b, i, cov); H = h if H is None else H.intersection(h)
    groove = V5.path_in(b, 'head', FG)
    feat = unary_union([Point(PIN[el]).buffer(3.5), LineString(groove).buffer(2.3 / 2 + 2.0)])
    lever = feat.convex_hull
    print('fist lever %s: hull %.0f mm2, outside always-hidden %.1f mm2 | elbow-to-pin span %.1f mm' % (s, lever.area, lever.difference(H).area, np.linalg.norm(PIN[el] - groove.mean(0))))
    res[s] = dict(H=H, groove=groove, lever=lever, el=PIN[el])
pickle.dump(res, open('/home/claude/drive/fistlev.pkl', 'wb'))
