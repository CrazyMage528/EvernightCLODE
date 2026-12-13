# What mount reproduces the author's collar? pivot on part A + pin on part B riding in a slot of the collar (angle = direction pivot->pin)
import numpy as np, json, itertools
from scipy.optimize import least_squares
A = np.load('collar_ang.npy')                                    # rows: i, angCAD, ...
res = []
import cv2
W2R = np.array([[5, 0, 380], [0, -5, 730], [0, 0, 1.]]); R2W = np.linalg.inv(W2R)
exec(open('collartrack.py').read().split("def rel_angle")[0].split("res = []")[0])
# re-run tracking to get full collar motions
Ms = {}
for i in range(54):
    f = cv2.cvtColor(cv2.imread('ref54/r%02d.png' % i), cv2.COLOR_BGR2GRAY).astype(np.float32)
    G = W2R @ Dm(ours['armR'][i]) @ np.linalg.inv(Dm(ours['armR'][16])) @ R2W; E = G[:2].astype(np.float32)
    try: cc, E = cv2.findTransformECC(cv2.GaussianBlur(t, (0, 0), 1.2), cv2.GaussianBlur(f, (0, 0), 1.2), E, cv2.MOTION_EUCLIDEAN, (3, 200, 1e-6), mask, 3)
    except cv2.error: continue
    if cc > 0.9: Ms[i] = R2W @ np.vstack([E, [0, 0, 1]]) @ W2R
fr = sorted(Ms); print('frames with a good collar track:', len(fr))
D = auth                                                          # author drivers for the CAD fit
parts = ['torso', 'headN', 'armR', 'armL', 'world']
def P(part, i):
    if part == 'world': return np.eye(3)
    return Dm(D[part][i]) @ np.linalg.inv(Dm(D[part][16]))          # part motion 16 -> i
def model(x, a, b):
    p16 = x[:2]; q16 = x[2:4]; out = []
    for i in fr:
        p = (P(a, i) @ np.r_[p16, 1])[:2]; q = (P(b, i) @ np.r_[q16, 1])[:2]
        ang = np.arctan2(*(q - p)[::-1]) - np.arctan2(*(q16 - p16)[::-1])
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        Mm = np.eye(3); Mm[:2, :2] = R; Mm[:2, 2] = p - R @ p16          # rotate about the pivot, pivot carried by A
        # compare on collar points (brooch area box corners in world)
        for c in ((-22, 22), (12, 22), (-10, 48), (6, 48)):
            out += list((Mm @ np.r_[c, 1])[:2] - (Ms[i] @ np.r_[c, 1])[:2])
    return np.array(out)
best = []
for a, b in itertools.permutations(parts, 2):
    bb = None
    for p0 in ([-5, 25], [0, 10], [-10, 40]):
        for q0 in ([0, 50], [-5, 0], [10, 30]):
            try: s = least_squares(model, [*p0, *q0], args=(a, b))
            except Exception: continue
            if bb is None or s.cost < bb.cost: bb = s
    r = bb.fun.reshape(-1, 2); d = np.hypot(r[:, 0], r[:, 1])
    best.append((d.mean(), d.max(), a, b, bb.x))
best.sort(key=lambda z: z[0])
for m, M, a, b, x in best[:8]: print('pivot on %-6s pin on %-6s  mean %.2f max %.2f mm   pivot16 %s pin16 %s' % (a, b, m, M, np.round(x[:2], 1), np.round(x[2:], 1)))
# baselines: collar rigid on one part
for a in parts:
    d = []
    for i in fr:
        for c in ((-22, 22), (12, 22), (-10, 48), (6, 48)):
            d.append(np.linalg.norm((P(a, i) @ np.r_[c, 1])[:2] - (Ms[i] @ np.r_[c, 1])[:2]))
    print('rigid on %-6s mean %.2f max %.2f mm' % (a, np.mean(d), np.max(d)))
