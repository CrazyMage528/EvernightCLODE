# Split the neck off the collar layer into its own layer (rides with the head), cut along the collar's V outline:
# the collar keeps everything within OUT px of its white / lapel body (so the outline stays whole and smooth).
import numpy as np, cv2, json, sys
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
D = sys.argv[1]; EXT_DN = float(sys.argv[2]); OUT = 15
C = cv2.imread(D + '08_g_воротник.png', -1)
cx = lambda x: int(round((x - xmin) * 25)); cy = lambda y: int(round((ymax - y) * 25))
b, g, r, a = [C[..., k].astype(int) for k in range(4)]; lum = (r + g + b) / 3
white = (a > 200) & (lum > 236) & (r - b < 20); dark = ((a > 200) & (lum < 120)).astype(np.uint8)
wide = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8)) > 0
body = white | wide
dist = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 5)
win = np.zeros(a.shape, bool); win[cy(67):cy(58.5), cx(-5.5):cx(17.5)] = True
# rows above the body top in each column
above = np.zeros(a.shape, bool); cut = {}
for x in range(cx(-5.5), cx(17.5)):
    colb = body[cy(67):cy(57.5), x].astype(np.uint8)
    run = np.convolve(colb, np.ones(10, np.uint8), 'valid')            # first run of >=10 body px (ignore stray light pixels)
    rows = np.where(run >= 10)[0]
    if len(rows) == 0: continue
    top = cy(67) + rows[0]; above[:top, x] = True; cut[x] = top
ks = np.array(sorted(cut))
for x in range(ks.min(), ks.max()):                                     # columns with no collar body (V vertex line): interpolate
    if x in cut: continue
    l = ks[ks < x].max(); rr = ks[ks > x].min()
    if rr - l <= 80: cut[x] = int(round(cut[l] + (cut[rr] - cut[l]) * (x - l) / (rr - l))); above[:cut[x], x] = True
neck = win & above & (a > 8) & (dist > OUT)
N = np.zeros_like(C); N[neck] = C[neck]
# extension down behind the collar: per column copy of the neck paint (or the neck line colour) from just above the outline
ext = int(EXT_DN * 25)
for x, top in cut.items():
    rows = np.where(neck[:, x])[0]
    if len(rows) < 20: continue
    yb = rows.max()
    w = N[max(yb - 60, 0):yb - 6, x]; w = w[w[:, 3] > 200]
    if len(w) == 0: continue
    lw = w[:, :3].astype(int).mean(1)
    src = np.median(w[lw < 120], 0) if (lw < 120).mean() > 0.7 else np.median(w[lw >= 120], 0)
    N[yb - 4:top + ext, x] = src.astype(np.uint8)
Cn = C.copy(); Cn[neck, 3] = 0
cv2.imwrite(D + '08_g_воротник.png', Cn); cv2.imwrite(D + 'шея.png', N)
ys, xs = np.where(N[..., 3] > 0)
print('neck pixels %d, world x %.1f..%.1f y %.1f..%.1f' % (neck.sum(), xmin + xs.min() / 25, xmin + xs.max() / 25, ymax - ys.max() / 25, ymax - ys.min() / 25))
