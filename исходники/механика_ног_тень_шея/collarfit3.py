# Collar mount that can actually be built with the plate order dress(torso) < collar < head:
# one point carried by the head must sit where the head plate overlaps the collar plate; the torso point where dress and collar overlap.
import numpy as np, json, cv2, itertools
from scipy.optimize import least_squares
exec(open('collarfit.py').read().split("best = []")[0])
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
V = '/home/claude/legmech/lay_band/'
al = lambda f: (cv2.imread(V + f, -1)[..., 3] > 128).astype(np.uint8)
col, head, dress = al('08_g_воротник.png'), al('09_g_голова.png'), al('05_p_платье_wb.png')
dt = lambda m: cv2.distanceTransform(m, cv2.DIST_L2, 5) / 25
reg = {'headN': dt(col & dress), 'torso': dt(col & dress)}   # head carrier sits behind the dress; its pin goes through a dress slot hidden by the collar
MARG = {'headN': 3.0, 'torso': 3.0}
def depth(part, x, y):
    px, py = (x - xmin) * 25, (ymax - y) * 25
    m = reg[part]
    if not (0 <= py < m.shape[0] - 1 and 0 <= px < m.shape[1] - 1): return -20.
    return float(cv2.getRectSubPix(m, (1, 1), (float(px), float(py)))[0, 0])
def model2(x, a, b):
    r = model(x, a, b)
    pen = [max(0, MARG[a] - depth(a, *x[:2])) * 3, max(0, MARG[b] - depth(b, *x[2:])) * 3]
    return np.r_[r, pen]
ys, xs = np.nonzero(reg['headN'] > MARG['headN']); hs = np.c_[xmin + xs / 25, ymax - ys / 25][::4000]
ys, xs = np.nonzero(reg['torso'] > MARG['torso']); ts = np.c_[xmin + xs / 25, ymax - ys / 25][::4000]
print('head∩collar candidates', len(hs), 'y range %.1f..%.1f' % (hs[:, 1].min(), hs[:, 1].max()), '| torso∩collar', len(ts))
out = {}
for a, b in (('torso', 'headN'), ('headN', 'torso')):
    best = None
    for h in hs[::max(1, len(hs) // 12)]:
        for t in ts[::max(1, len(ts) // 6)]:
            x0 = np.r_[h, t] if a == 'headN' else np.r_[t, h]
            s = least_squares(model2, x0, args=(a, b))
            if best is None or s.cost < best.cost: best = s
    r = model(best.x, a, b).reshape(-1, 2); d = np.hypot(*r.T)
    print('pivot on %s, pin on %s: mean %.2f max %.2f mm | pivot16 %s (depth %.1f) pin16 %s (depth %.1f)' % (a, b, d.mean(), d.max(), np.round(best.x[:2], 1), depth(a, *best.x[:2]), np.round(best.x[2:], 1), depth(b, *best.x[2:])))
    out[a + '_' + b] = dict(pivot=list(map(float, best.x[:2])), pin=list(map(float, best.x[2:])), mean=float(d.mean()), max=float(d.max()))
json.dump(out, open('collar_geo3.json', 'w'), indent=1)
