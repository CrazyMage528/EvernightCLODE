# Track the viewer's-left and right thighs in the 54 clean CAD frames: side outlines -> axis; painted shadow edge -> point on the leg.
import numpy as np, cv2, json
SEAT = 780                      # seat top in render px (world y = -10 mm)
def edges_row(g, y, cx, half=75):
    row = g[y, max(0, cx - half - 40):cx + half + 40].astype(int); x0 = max(0, cx - half - 40)
    dark = np.where(row < 95)[0] + x0
    L = dark[dark < cx]; R = dark[dark > cx]
    if len(L) == 0 or len(R) == 0: return None
    return L.max(), R.min()
def track(img, cx_guess, rows):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); b, gg, r = [img[..., k].astype(int) for k in range(3)]
    pts = []
    for y in rows:
        e = edges_row(g, y, cx_guess)
        if e is None: continue
        xl, xr = e; w = xr - xl
        # inside must be skin-like (light, not dress/frill): mean of interior
        inner = img[y, xl + 3:xr - 2].astype(int)
        if len(inner) < 10: continue
        if inner.mean() < 170 or not (60 < w < 115): continue
        pts.append((y, xl, xr)); cx_guess = (xl + xr) // 2
    return np.array(pts)
res = {}
for side, cx0 in (('L', 300), ('R', 445)):
    out = []
    for i in range(54):
        img = cv2.imread('ref54/r%02d.png' % i)
        rows = list(range(SEAT - 4, 650, -1))
        P = track(img, cx0, rows)
        if len(P) < 8: out.append(None); continue
        # keep the contiguous run from the seat upward (stop where the hem starts)
        keep = [0]
        for k in range(1, len(P)):
            if P[k - 1][0] - P[k][0] <= 2: keep.append(k)
            else: break
        P = P[keep]
        ys = P[:, 0].astype(float); xc = (P[:, 1] + P[:, 2]) / 2
        kx, bx = np.polyfit(ys, xc, 1)                                   # centre line x = kx*y + bx
        # painted shadow edge along the centre line: salmon (r-b big) above, cream below
        yy = np.arange(int(ys.min()), int(ys.max()) + 1); xx = (kx * yy + bx).round().astype(int)
        rb = img[yy, xx, 2].astype(int) - img[yy, xx, 0].astype(int)
        sal = rb > 40
        edge = None
        if sal.any() and (~sal).any():
            # lowest salmon pixel followed by cream
            idx = np.where(sal[:-1] & ~sal[1:])[0]
            if len(idx): edge = float(yy[idx.max()] + 0.5)
        out.append(dict(i=i, ytop=float(ys.min()), kx=float(kx), bx=float(bx), edge=edge, width=float(np.median(P[:, 2] - P[:, 1]))))
        cx0 = int(kx * 770 + bx)
    res[side] = out
    ok = [o for o in out if o and o['edge'] is not None]
    print(side, 'frames tracked', sum(o is not None for o in out), 'with shadow edge', len(ok))
json.dump(res, open('track.json', 'w'))
# quick visual check
tiles = []
for i in (0, 9, 18, 27, 36, 45):
    img = cv2.imread('ref54/r%02d.png' % i)
    for side in ('L', 'R'):
        o = res[side][i]
        if not o: continue
        for y in range(int(o['ytop']), SEAT):
            x = int(o['kx'] * y + o['bx']); img[y, x] = (255, 0, 0)
        if o['edge']: cv2.circle(img, (int(o['kx'] * o['edge'] + o['bx']), int(o['edge'])), 4, (0, 255, 0), -1)
        cv2.line(img, (int(o['kx'] * o['ytop'] + o['bx']) - 40, int(o['ytop'])), (int(o['kx'] * o['ytop'] + o['bx']) + 40, int(o['ytop'])), (0, 0, 255), 1)
    tiles.append(img[640:800, 200:560])
cv2.imwrite('/tmp/track.png', cv2.resize(np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])]), None, fx=1.3, fy=1.3))
