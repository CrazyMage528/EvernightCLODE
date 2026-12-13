# Which leg mount reproduces the author's thigh (painted point E_i, 52 frames)?
import json, numpy as np
from scipy.optimize import least_squares
T = json.load(open('track.json'))['L']; auth = json.load(open('/home/claude/work/cad.json'))['drv']
def w(X, Y): return np.array([(X - 380) / 5, (730 - Y) / 5])
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
fr = [o['i'] for o in T if o and o['edge'] is not None]
E = np.array([w(o['kx'] * o['edge'] + o['bx'], o['edge']) for o in T if o and o['edge'] is not None])
TOR = [Dm(auth['torso'][i]) for i in fr]
def rep(name, r, x):
    r = r.reshape(-1, 2); d = np.hypot(r[:, 0], r[:, 1]); print('%-58s mean %.2f  max %.2f mm   params %s' % (name, d.mean(), d.max(), np.round(x, 1)))
# A) rigidly fixed to the torso
P = np.array([np.linalg.inv(M) @ np.r_[e, 1] for M, e in zip(TOR, E)])[:, :2]; r = (P - P.mean(0)).ravel(); rep('A rigid on the torso', r, P.mean(0))
# B) hinge fixed in the world (base), any angle: |E - b| constant
def fB(x): b = x[:2]; R = x[2]; return np.hypot(*(E - b).T) - R
s = least_squares(fB, [-15, -40, 40]); rep('B hinge at the base (like ours), free angle', np.c_[s.fun, 0 * s.fun].ravel(), s.x)
# C) hinge on the torso (hip), free angle: |E - hip_i| constant
def fC(x):
    h = np.array([(M @ np.r_[x[:2], 1])[:2] for M in TOR]); return np.hypot(*(E - h).T) - x[2]
s = least_squares(fC, [-12, -15, 10]); rep('C hinge at the hip on the torso, free angle', np.c_[s.fun, 0 * s.fun].ravel(), s.x)
# D) hip pin on the torso + fixed base pin in a slot along the leg (angle determined by both)
def fD(x):
    hl, b, sE, v = x[:2], x[2:4], x[4], x[5]; out = []
    for M, e in zip(TOR, E):
        h = (M @ np.r_[hl, 1])[:2]; d = b - h; d /= np.linalg.norm(d); n = np.array([-d[1], d[0]])
        out.append(h + sE * d + v * n - e)
    return np.array(out).ravel()
s = least_squares(fD, [-12, -15, -15, -60, 10, 0]); rep('D hip pin on torso + base pin in a slot along the leg', s.fun, s.x)
xD = s.x
# predicted leg tilt from D vs our legLg tilt
ours = json.load(open('/home/claude/work/cad_V5v.json'))['drv']
tilt = []
for i in range(54):
    h = (Dm(auth['torso'][i]) @ np.r_[xD[:2], 1])[:2]; d = xD[2:4] - h; tilt.append(np.degrees(np.arctan2(d[0], -d[1])))
tilt = np.array(tilt)
p16 = ours['legLg'][16][2]
print('D: leg tilt range %.1f..%.1f deg; our leg angle range (rel. to f16) %.1f..%.1f' % ((tilt - tilt[16]).min(), (tilt - tilt[16]).max(), min(p[2] for p in ours['legLg']) - p16, max(p[2] for p in ours['legLg']) - p16))
np.save('xD.npy', xD)
