# New head layer: the author's hairstyle (with clips and flower) from the CAD reference + the face already transplanted.
# Hair the video never shows (behind the fists and sleeves, below the chin) comes from our head, layered BEHIND the reference hair.
import numpy as np, cv2
R = cv2.imread('ref_head_canvas2.png'); valid = np.load('ref_valid.npy')
H = cv2.imread('head_face_cad.png', cv2.IMREAD_UNCHANGED); ourA = H[..., 3].astype(np.float32) / 255; ourC = H[..., :3].astype(np.float32)
paste = np.load('paste_mask.npy')
Hh, Ww = valid.shape; yy, xx = np.mgrid[0:Hh, 0:Ww]
lum = cv2.cvtColor(R, cv2.COLOR_BGR2GRAY); hsv = cv2.cvtColor(R, cv2.COLOR_BGR2HSV)
# --- 1) reference head silhouette: background flooded from outside, stopped by the dark outline
dark = (lum < 150).astype(np.uint8); barrier = cv2.dilate(dark, np.ones((7, 7), np.uint8))
ns0 = np.load('never_seen_canvas.npy')
bglike = (((lum > 185) & (hsv[..., 1] < 34) & (barrier == 0)) | ~valid)
n, cc = cv2.connectedComponents(bglike.astype(np.uint8), connectivity=4)
outside = np.isin(cc, np.unique(np.r_[cc[0, :], cc[-1, :], cc[:, 0], cc[:, -1], cc[520, 1000], cc[520, 2700]])) & bglike
inside = cv2.morphologyEx((~outside).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
# --- 2) where the reference is trusted
ns = np.load('never_seen_canvas.npy'); fistL = cv2.dilate(ns.astype(np.uint8), np.ones((15, 15), np.uint8))
fistR = np.zeros_like(fistL)
below = yy > 1955                                                # below the chin: collar and sleeves in the video
refK = inside & (fistL == 0) & (fistR == 0) & ~below
# --- 3) reference colours, flattened onto our palettes per region
HAIR = np.array([[232, 224, 249], [209, 199, 250], [151, 142, 199], [5, 4, 53]], np.float32)
FLOW = np.array([[230, 223, 246], [116, 110, 133], [64, 59, 71], [11, 7, 27]], np.float32)
CLIP = np.array([[232, 224, 249], [208, 200, 250], [18, 13, 80]], np.float32)
fl = np.zeros((Hh, Ww), np.uint8)
dk = ((lum < 120) & (yy > 640) & (yy < 1180) & (xx > 2150) & (xx < 2720)).astype(np.uint8)
n2, l2, st2, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(dk, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)))
big = 1 + np.argmax(st2[1:, 4]); hull = cv2.convexHull(np.argwhere(l2 == big)[:, ::-1].astype(np.int32)); cv2.fillPoly(fl, [hull], 1)
fl_dark = cv2.morphologyEx((l2 == big).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
inv = (1 - fl_dark).astype(np.uint8); mm = np.zeros((Hh + 2, Ww + 2), np.uint8); cv2.floodFill(inv, mm, (0, 0), 0)
fl = cv2.dilate(fl_dark | inv, np.ones((5, 5), np.uint8))
clip = np.zeros((Hh, Ww), np.uint8); clip[1160:1330, 2330:2560] = 1
def flatten(sub, pal, sigma):
    ls = cv2.cvtColor(sub.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32); lp = cv2.cvtColor(pal[None].astype(np.uint8), cv2.COLOR_BGR2LAB)[0].astype(np.float32)
    d = np.stack([((ls - lp[k]) ** 2).sum(-1) for k in range(len(pal))], -1); best = d.argmin(-1)
    sc = np.stack([cv2.GaussianBlur((best == k).astype(np.float32), (0, 0), sigma) for k in range(len(pal))], -1)
    return cv2.GaussianBlur(pal[sc.argmax(-1)], (0, 0), 0.6)
y0, y1, x0, x1 = 450, 2150, 850, 2950
F = np.zeros((Hh, Ww, 3), np.float32)
F[y0:y1, x0:x1] = flatten(R[y0:y1, x0:x1], HAIR, 2.0)
Ff = flatten(R[y0:y1, x0:x1], FLOW, 1.6)
blk = (np.abs(Ff - FLOW[3]).sum(-1) < 30).astype(np.uint8)                      # flower: the part's dark side band -> front grey
thick = cv2.dilate(cv2.morphologyEx(blk, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))), np.ones((3, 3), np.uint8)) & blk
Ff[thick > 0] = FLOW[2]
flc = fl[y0:y1, x0:x1].astype(np.uint8); ring = (cv2.morphologyEx(flc, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0) & (flc > 0)
Ff[ring] = FLOW[3]; Fc = flatten(R[y0:y1, x0:x1], CLIP, 1.4)
F[y0:y1, x0:x1] = np.where(fl[y0:y1, x0:x1, None] > 0, Ff, F[y0:y1, x0:x1])
F[y0:y1, x0:x1] = np.where(clip[y0:y1, x0:x1, None] > 0, Fc, F[y0:y1, x0:x1])
# --- 4) where we cut the reference hair (fist zones, below the chin), fade it into our hair behind instead of a hard edge
Uz = ((fistL > 0) | (fistR > 0) | below).astype(np.uint8)
dist = cv2.distanceTransform(1 - Uz, cv2.DIST_L2, 5)
fade = np.clip(dist / 35.0, 0, 1)
# --- 4b) our lower hair is wider than the author's: pull it in so its outer edges meet the reference silhouette
dxv = np.interp(np.arange(Ww), [0, 1300, 1450, 2150, 2600, Ww], [0, 0, 0, 0, 0, 0]).astype(np.float32)
wy = np.clip((yy - 1350) / 150.0, 0, 1).astype(np.float32)
mapx = (xx - dxv[None, :] * wy).astype(np.float32); mapy = yy.astype(np.float32)
ourC = cv2.remap(ourC, mapx, mapy, cv2.INTER_LINEAR); ourA = cv2.remap(ourA, mapx, mapy, cv2.INTER_LINEAR)
# --- 5) compose: our lower hair behind, the reference head on top, our transplanted face details on top of that
low = cv2.GaussianBlur((yy > 1450).astype(np.float32), (0, 0), 3)
dref = cv2.distanceTransform((~inside).astype(np.uint8), cv2.DIST_L2, 5)
nsz = cv2.dilate(ns.astype(np.uint8), np.ones((41, 41), np.uint8)) > 0
allowed = ((dref < 14) | nsz | ~valid).astype(np.float32)          # our hair only where the author shows hair, or where the video never shows anything
allowed = cv2.GaussianBlur(allowed, (0, 0), 1.0)
backA = ourA * low * allowed
# where our hair is cut by that limit (not its own edge), give it an outline
ourin = (ourA > 0.5).astype(np.uint8); kept = ((backA > 0.5)).astype(np.uint8)
cutb = (cv2.morphologyEx(kept, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0) & (cv2.erode(ourin, np.ones((13, 13), np.uint8)) > 0) & (kept > 0) & ~inside
ourC_raw = ourC.copy()
ourC[cutb] = (5, 4, 53)
hard = cv2.GaussianBlur(((ns0 == 0) & ~below).astype(np.float32), (0, 0), 1.0)
under = cv2.GaussianBlur((backA > 0.5).astype(np.float32), (0, 0), 4.0)
refA = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 1.0) * (fade * under + hard * (1 - under))
C = F * refA[..., None] + ourC * (1 - refA[..., None])
A = refA + backA * (1 - refA)
pm = cv2.GaussianBlur(paste.astype(np.float32), (0, 0), 1.0)[..., None]
Hc = H[..., :3].astype(np.float32); Ha = H[..., 3].astype(np.float32) / 255
C = C * (1 - pm) + Hc * pm; A = np.maximum(A, pm[..., 0] * Ha)
out = np.dstack([np.clip(C, 0, 255).astype(np.uint8), np.clip(A * 255, 0, 255).astype(np.uint8)]); out[out[..., 3] < 3] = 0
n3, l3, st3, _ = cv2.connectedComponentsWithStats((out[..., 3] > 20).astype(np.uint8))
for i in range(1, n3):
    if st3[i, 4] < 4000: out[l3 == i] = 0                                         # stray specks
# enclosed see-through spots that the author's video only shows rarely (next to the fists): fill them with our hair behind
al = (out[..., 3] > 128).astype(np.uint8); n4, l4, st4, _ = cv2.connectedComponentsWithStats(1 - al, connectivity=4)
for k in range(1, n4):
    x, y, w, h, area = st4[k]
    if x == 0 or y == 0 or x + w >= Ww or y + h >= Hh: continue
    m = l4 == k
    if ourA[m].mean() > 0.5:
        m = cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        ra = refA[m][:, None]; cn = F[m] * ra + ourC_raw[m] * (1 - ra); an = ra[:, 0] + ourA[m] * (1 - ra[:, 0])
        out[m] = np.hstack([np.clip(cn, 0, 255), np.clip(an * 255, 0, 255)[:, None]]).astype(np.uint8)
        print('filled spot', (x, y, w, h), area)
cv2.imwrite('head_ref_hair2c.png', out)
def on(x, bg):
    a = x[..., 3:4] / 255.; return (x[..., :3] * a + np.array(bg) * (1 - a)).astype(np.uint8)
cv2.imwrite('dbg_hair2b.png', cv2.resize(np.hstack([on(H, (0, 200, 0))[350:2350, 750:3050], on(out, (0, 200, 0))[350:2350, 750:3050]]), None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA))
