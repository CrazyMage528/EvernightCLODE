# A front plate of the bar (between braids and arms) carries the two arm grooves; posts through the braid slot join it to the bar.
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
RP, CLR = 1.5, 1.2
def to_body(b, i, g):
    P = POSE5[b][i]; return affinity.rotate(affinity.translate(g, -P[0], -P[1]), -P[2], origin=(0, 0))
front_parts = [p for p in FIG if G6['SLOT'][p] >= 1]
H = None; BR = None
for i in range(N):
    cov = unary_union([tf(G6['SKIN'][p], MM[p][i]) for p in front_parts] + [SEATZ])
    h = to_body('bar', i, cov); H = h if H is None else H.intersection(h)
    br = to_body('bar', i, unary_union([wfig(c, i) for c in ('braidL', 'braidR')]).buffer(RP + CLR)); BR = br if BR is None else BR.union(br)
gL = V5.path_in('bar', 'armL', P2('aLQ')); gR = V5.path_in('bar', 'armR', P2('aRQ'))
SLOTW, WALL = 2.3, 2.0
grooves = [LineString(g).buffer(SLOTW / 2 + WALL) for g in (gL, gR)]
for n_, g in zip(('aLQ', 'aRQ'), grooves):
    print('groove %s: length %.1f mm, outside always-hidden region: %.1f mm2' % (n_, LineString(gL if n_ == 'aLQ' else gR).length, g.difference(H).area))
postfree = H.buffer(-(RP + 1.0)).difference(BR)
print('barF hidden region %.0f mm2, post-free region %.0f mm2' % (H.area, postfree.area))
pickle.dump({'H': H, 'postfree': postfree, 'gL': gL, 'gR': gR}, open('/home/claude/drive/barf.pkl', 'wb'))
