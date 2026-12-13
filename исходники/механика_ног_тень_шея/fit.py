# Author's left thigh from the CAD video: is it hinged in the world (at the base) or on the torso (at the hip)?
import json, numpy as np
T = json.load(open('track.json'))['L']
cad = json.load(open('/home/claude/work/cad.json'))['drv']; ours = json.load(open('/home/claude/work/cad_V5v.json'))['drv']
def w(X, Y): return np.array([(X - 380) / 5, (730 - Y) / 5])
rows = []
for o in T:
    if not o or o['edge'] is None: continue
    i = o['i']; k = o['kx']
    E = w(k * o['edge'] + o['bx'], o['edge']); H = w(k * o['ytop'] + o['bx'], o['ytop'])
    d = np.array([k, -1.]) / np.hypot(k, 1)            # world, pointing down the leg
    n = np.array([-d[1], d[0]])
    rows.append((i, E, H, d, n, np.linalg.norm(E - H)))
idx = np.array([r[0] for r in rows]); band = np.array([r[5] for r in rows])
ang = np.degrees(np.array([np.arctan2(r[3][0], -r[3][1]) for r in rows]))
print('frames used', len(rows))
print('visible band (hem -> painted edge) along the centre line: %.1f .. %.1f mm' % (band.min(), band.max()))
print('leg tilt (deg from vertical): %.1f .. %.1f' % (ang.min(), ang.max()))
def Rz(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s], [s, c]])
def fit(frame_of):     # find leg point q=(u,v) s.t. its position in a given frame (world or torso) is constant
    A = []; b = []
    for (i, E, H, d, n, _) in rows:
        M, t = frame_of(i)                            # p_frame = M @ p_world + t
        # M(E + u d + v n) + t = P  ->  u*Md + v*Mn - P = -(M E + t)
        for r_ in range(2):
            row = np.zeros(4); row[0] = (M @ d)[r_]; row[1] = (M @ n)[r_]; row[2 + r_] = -1
            A.append(row); b.append(-(M @ E + t)[r_])
    A = np.array(A); b = np.array(b); x, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = (A @ x - b).reshape(-1, 2); return x, np.sqrt((res ** 2).sum(1)).mean(), np.sqrt((res ** 2).sum(1)).max()
world = lambda i: (np.eye(2), np.zeros(2))
def torso(D):
    def f(i):
        p = D['torso'][i]; R = Rz(-np.radians(p[2])); return R, -R @ np.array(p[:2])
    return f
for name, F in (('hinge fixed in the world (base)', world), ('hinge on the torso (author torso)', torso(cad))):
    x, m, M = fit(F)
    print('%-36s leg point u=%.1f mm along the leg (from the painted edge, + = down), v=%.1f; residual mean %.2f max %.2f mm; hinge at %s' % (name, x[0], x[1], m, M, np.round(x[2:], 1)))
np.save('rows.npy', np.array([(r[0], *r[1], *r[3], r[5]) for r in rows]))
