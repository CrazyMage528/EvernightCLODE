# Angle of the painted shadow edge (salmon above / cream below) on each thigh, per frame. World convention: + = right end higher.
import numpy as np, cv2, sys, json
def seat(x): return 783.4 - 0.035 * x
def edge_cols(img):
    b, g, r = [img[..., k].astype(int) for k in range(3)]; rb = r - b; lum = (r + g + b) / 3
    cream = (lum > 215) & (rb < 35); salmon = (rb > 45) & (lum > 150)
    out = []
    for x in range(180, 560):
        y = int(seat(x)) - 1; n = 0
        while y > int(seat(x)) - 20 and not cream[y, x]: y -= 1
        while y > 600 and cream[y, x]: y -= 1; n += 1
        if n >= 6 and salmon[y - 4:y - 1, x].all(): out.append((x, y))
    return np.array(out)
def fit(img):
    P = edge_cols(img); res = []
    if len(P) == 0: return [None, None]
    cuts = np.where(np.diff(P[:, 0]) > 3)[0] + 1
    for c in np.split(P, cuts):
        if len(c) < 25: continue
        c = c[5:-5]
        keep = np.ones(len(c), bool)
        for _ in range(4):
            a, bb = np.polyfit(c[keep, 0], c[keep, 1], 1); rr = np.abs(c[:, 1] - (a * c[:, 0] + bb)); keep = rr < max(1.5, 2.5 * rr[keep].std())
        res.append(dict(ang=float(-np.degrees(np.arctan(a))), xc=float(c[keep, 0].mean()), yc=float((a * c[keep, 0] + bb).mean()), n=int(keep.sum()), x0=float(c[:, 0].min()), x1=float(c[:, 0].max())))
    res.sort(key=lambda d: d['xc'])
    L = [d for d in res if d['xc'] < 380]; R = [d for d in res if d['xc'] >= 380]
    return [max(L, key=lambda d: d['n']) if L else None, max(R, key=lambda d: d['n']) if R else None]
def load(src, i):
    if src == 'cad': return cv2.imread('ref54/r%02d.png' % i)
    im = cv2.imread('/home/claude/work/%s/f%02d.png' % (src, i), -1); a = im[..., 3:4] / 255.
    return (im[..., :3] * a + 128 * (1 - a)).astype(np.uint8)
out = {}
for src in sys.argv[1:]:
    rows = [fit(load(src, i)) for i in range(54)]; out[src] = rows
    for k, side in ((0, 'L'), (1, 'R')):
        a = np.array([r[k]['ang'] if r[k] else np.nan for r in rows]); y = np.array([r[k]['yc'] if r[k] else np.nan for r in rows])
        print('%-10s %s: found %2d/54  angle %+.1f..%+.1f (range %.1f°)  | every 6th: %s' % (src, side, np.isfinite(a).sum(), np.nanmin(a), np.nanmax(a), np.nanmax(a) - np.nanmin(a), np.round(a[::6], 1)))
json.dump(out, open('edgeangle.json', 'w'))
