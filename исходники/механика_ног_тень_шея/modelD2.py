# Model D with the measured centre line too: hip pin on the torso, base pin (fixed) in a slot along the leg.
import json, numpy as np
from scipy.optimize import least_squares
T = json.load(open('track.json'))['L']; auth = json.load(open('/home/claude/work/cad.json'))['drv']
def w(X, Y): return np.array([(X - 380) / 5, (730 - Y) / 5])
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
obs = []
for o in T:
    if not o: continue
    i = o['i']; ym = 0.5 * (o['ytop'] + 778)
    rec = dict(i=i, M=Dm(auth['torso'][i]), top=w(o['kx'] * (o['ytop'] + 3) + o['bx'], o['ytop'] + 3), bot=w(o['kx'] * 776 + o['bx'], 776))
    rec['E'] = w(o['kx'] * o['edge'] + o['bx'], o['edge']) if o['edge'] is not None else None
    obs.append(rec)
def pose(x, M):
    h = (M @ np.r_[x[0], x[1], 1])[:2]; d = x[2:4] - h; d /= np.linalg.norm(d); n = np.array([-d[1], d[0]])
    a = np.radians(x[6]); cd = np.cos(a) * d + np.sin(a) * n; cn = np.array([-cd[1], cd[0]])   # art centre line direction
    o = h + x[5] * n                                     # a point on the art centre line (lateral offset from the hip pin)
    return h, d, n, o, cd, cn
def resid(x, wl=0.5):
    r = []
    for ob in obs:
        h, d, n, o, cd, cn = pose(x, ob['M'])
        for p in (ob['top'], ob['bot']): r.append(wl * ((p - o) @ cn))                 # measured centre-line points must lie on the art centre line
        if ob['E'] is not None: r += list(o + x[4] * cd - ob['E'])                     # painted point
    return np.array(r)
best = None
for h0 in ([-17, -22], [-10, -15], [-20, -30]):
    for b0 in ([-20, -25], [-15, -45], [-30, -30]):
        s = least_squares(resid, [*h0, *b0, 8, 0, 0], loss='soft_l1', f_scale=1.0)
        if best is None or s.cost < best.cost: best = s
x = best.x; r = resid(x, 1.0)
pt = [];  ln = []; k = 0
for ob in obs:
    ln += [abs(r[k]), abs(r[k + 1])]; k += 2
    if ob['E'] is not None: pt.append(np.hypot(r[k], r[k + 1])); k += 2
print('hip pin (torso frame) %s, base pin (world) %s, painted point %.1f mm down the art centre line, centre line offset %.1f mm, angle %.1f deg' % (np.round(x[:2], 1), np.round(x[2:4], 1), x[4], x[5], x[6]))
print('fit: painted point mean %.2f max %.2f mm; centre line mean %.2f max %.2f mm' % (np.mean(pt), np.max(pt), np.mean(ln), np.max(ln)))
h16 = (Dm(auth['torso'][16]) @ np.r_[x[0], x[1], 1])[:2]; print('hip pin in the world at pose 16: %s (seat top is y=-10, hem around y=0)' % np.round(h16, 1))
np.save('xD2.npy', x)
