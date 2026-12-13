# Same tracker on CAD frames and on our renders: visible painted band (hem -> painted shadow edge) on the viewer's-left thigh
import numpy as np, cv2, json, sys
exec(open('track.py').read().split('res = {}')[0])
def bands(load):
    out = []; cx0 = 300
    for i in range(54):
        img = load(i); P = track(img, cx0, list(range(SEAT - 4, 650, -1)))
        if len(P) < 8: out.append(np.nan); continue
        keep = [0]
        for k in range(1, len(P)):
            if P[k - 1][0] - P[k][0] <= 2: keep.append(k)
            else: break
        P = P[keep]; ys = P[:, 0].astype(float); xc = (P[:, 1] + P[:, 2]) / 2; kx, bx = np.polyfit(ys, xc, 1)
        yy = np.arange(int(ys.min()), int(ys.max()) + 1); xx = (kx * yy + bx).round().astype(int)
        rb = img[yy, xx, 2].astype(int) - img[yy, xx, 0].astype(int); sal = rb > 40
        idx = np.where(sal[:-1] & ~sal[1:])[0]
        out.append(((yy[idx.max()] + 0.5) - ys.min()) / 5 if len(idx) else (0.0 if not sal.any() else (yy.max() - ys.min()) / 5))
        cx0 = int(kx * 770 + bx)
    return np.array(out)
def ours(d):
    def f(i):
        im = cv2.imread(f'/home/claude/work/{d}/f%02d.png' % i, -1); a = im[..., 3:4] / 255.
        return (im[..., :3] * a + np.array((200, 200, 200)) * (1 - a)).astype(np.uint8)
    return f
R = {'CAD автора': bands(lambda i: cv2.imread('ref54/r%02d.png' % i)), 'наше движение (v5)': bands(ours('frL5')), 'новая механика ног': bands(ours('frL5legs'))}
for k, v in R.items(): print('%-20s band %.1f .. %.1f mm (range %.1f)   ' % (k, np.nanmin(v), np.nanmax(v), np.nanmax(v) - np.nanmin(v)) + ' '.join('%4.1f' % v[i] for i in range(0, 54, 3)))
np.save('bands.npy', R, allow_pickle=True)
