# Right leg as a 4-bar instead of a base pin in a slot: leg pinned at the approved hip on the torso, and a link from a
# fixed pivot O on the panel to a point Q on the leg. Pick Q whose approved path is closest to a circle with O inside the box.
import numpy as np, json, sys
from motion import *
X2 = json.load(open('/home/claude/legmech/legfit2_x.json'))
def approved(key):
    x = np.array(X2[key]); hip_t, base = x[:2], x[2:4]; B16 = leg_frame(hip_t, base, T16a)
    return hip_t, [leg_frame(hip_t, base, Dm(C7['torso'][i])) @ np.linalg.inv(B16) for i in range(54)]
def circfit(P):
    A = np.c_[2 * P, np.ones(len(P))]; b = (P ** 2).sum(1); c = np.linalg.lstsq(A, b, rcond=None)[0]
    O = c[:2]; r = np.sqrt(c[2] + O @ O); e = np.linalg.norm(P - O, axis=1) - r; return O, r, np.abs(e).max()
key = sys.argv[1] if len(sys.argv) > 1 else 'legR'
hip_t, MA = approved(key)
best = []
for qx in np.arange(-40, 41, 1.0):
    for qy in np.arange(-40, -8, 1.0):
        Q = np.array([qx, qy]); P = np.array([(M @ np.r_[Q, 1])[:2] for M in MA])
        if P[:, 1].min() < -38 or P[:, 1].max() > -12: continue                 # Q must stay inside the box, below the seat
        O, r, e = circfit(P)
        if not (-58 < O[0] < 58 and -39 < O[1] < -13 and 6 < r < 45): continue
        best.append((e, qx, qy, O[0], O[1], r))
best.sort(); print(key, 'best Q candidates (max radial err, Q, O, r):')
for b in best[:8]: print('   err %.3f  Q (%.0f, %.0f)  O (%.1f, %.1f)  r %.1f' % b)
json.dump(best[:30], open('fourbar_%s.json' % key, 'w'))
