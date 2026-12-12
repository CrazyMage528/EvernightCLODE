# Author's face (eyes, brows, lid marks, mouth) from the CAD reference onto our head layer, cleaned to flat cel colours.
# Our hair, head outline and chin stay. Source fitted so that its face outline matches ours.
import numpy as np, cv2, sys
IN = sys.argv[1] if len(sys.argv) > 1 else '/home/claude/v2in/head_nostub.png'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'head_face_cad.png'
K = float(sys.argv[3]) if len(sys.argv) > 3 else 1.07
box = np.load('cad_face_box.npy'); x0, y0 = box[:2]; eL = (box[4:6] - (x0, y0)) * 4; eR = (box[6:8] - (x0, y0)) * 4
src = cv2.imread('cad_face_x4.png')
H = cv2.imread(IN, cv2.IMREAD_UNCHANGED); Hh, Ww = H.shape[:2]; ourB = H[..., :3].copy()
cL, cR = np.array([1562.9, 1420.9]), np.array([2142.8, 1469.7]); mid = (cL + cR) / 2; ed = np.linalg.norm(cR - cL)
tL, tR = mid + (cL - mid) * K, mid + (cR - mid) * K
d = eR - eL; cd = tR - tL; s = np.linalg.norm(cd) / np.linalg.norm(d); a = np.arctan2(cd[1], cd[0]) - np.arctan2(d[1], d[0])
A = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); M = np.c_[A, tL - A @ eL]
S = cv2.warpAffine(src, M, (Ww, Hh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
DARK = np.array([30, 21, 29], np.float32)                     # our brow / lash colour
IRIS = np.array([[141, 123, 252], [63, 37, 193], [58, 35, 143], [246, 246, 252]], np.float32)
ELL = lambda: np.zeros((Hh, Ww), np.uint8)

def dark(img, thr): return (img.astype(int).sum(2) < thr).astype(np.uint8)
def red_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); return (((hsv[..., 0] < 12) | (hsv[..., 0] > 165)) & (hsv[..., 1] > 70)).astype(np.uint8)
def comps_in(mask, roi, maxw, maxh, minarea=30):
    out = np.zeros_like(mask); n, lab, st, _ = cv2.connectedComponentsWithStats(mask * roi)
    for i in range(1, n):
        x, y, w, h, ar = st[i]
        if w <= maxw and h <= maxh and ar >= minarea: out[lab == i] = 1
    return out
def iris(img, e, rx, ry):
    el = ELL(); cv2.ellipse(el, tuple(int(v) for v in e), (int(rx), int(ry)), 0, 0, 360, 1, -1)
    r = cv2.morphologyEx(red_mask(img) & el, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(r); r = (lab == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
    inv = (1 - r).astype(np.uint8); mm = np.zeros((Hh + 2, Ww + 2), np.uint8); cv2.floodFill(inv, mm, (0, 0), 0)
    return r | inv
def parts(img, thr, eyes, rx, ry, BW, grow):
    dk = dark(img, thr); P = {}
    bars0 = cv2.dilate(cv2.morphologyEx(dk, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))), np.ones((9, 9), np.uint8))
    P['iris'] = [iris(img, e, rx, ry) & (1 - bars0 * (np.arange(Hh)[:, None] < e[1] - 0.12 * ed)) for e in eyes]
    P['eye'] = [cv2.dilate(i, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))) for i in P['iris']]
    bars = cv2.morphologyEx(dk, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
    roi = ELL()
    for e in eyes: roi[int(e[1] - 0.45 * ed):int(e[1] - 0.05 * ed), int(e[0] - BW * ed):int(e[0] + BW * ed)] = 1
    P['brow'] = cv2.dilate(bars * roi, np.ones((7, 7), np.uint8))
    roi2 = ELL()
    for e in eyes: roi2[int(e[1] - 0.50 * ed):int(e[1] - 0.18 * ed), int(e[0] - 0.30 * ed):int(e[0] + 0.30 * ed)] = 1
    P['lid'] = cv2.dilate(comps_in(dk & (1 - cv2.dilate(bars, np.ones((5, 5), np.uint8))), roi2, 0.3 * ed, 0.06 * ed, 150), np.ones((7, 7), np.uint8))
    roi3 = ELL(); roi3[int(1690 - 0.12 * ed):int(1690 + 0.12 * ed), int(1850 - 0.3 * ed):int(1850 + 0.3 * ed)] = 1
    P['mouth'] = cv2.dilate(comps_in(dk, roi3, 0.3 * ed, 0.1 * ed, 10), np.ones((9, 9), np.uint8))
    return P
po = parts(ourB, 300, [cL, cR], 0.27 * ed, 0.22 * ed, 0.62, 45)
ps = parts(S, 330, [tL, tR], 0.34 * ed, 0.24 * ed, 0.56, 37)
# --- 1) take our features off ---------------------------------------------------------------
# hole = our eyes, brows, lid marks, mouth. Inside it: hair/skin colour filled in from around (lines kept out of it),
# hair lines that ran under our brows are bridged across the hole.
E = (po['eye'][0] | po['eye'][1] | po['lid'] | po['mouth'] | cv2.dilate(po['brow'], np.ones((5, 5), np.uint8))).astype(np.uint8)
# the old brows had a pale halo around them: take it out as well
skin_c = np.median(ourB[1550:1650, 1700:2000].reshape(-1, 3), 0)
halo = (cv2.dilate(po['brow'], np.ones((31, 31), np.uint8)) > 0) & (ourB.astype(int).sum(2) > skin_c.sum() + 12)
E = (E | halo).astype(np.uint8)
y_0, y_1, x_0, x_1 = 1000, 2000, 1150, 2550
sub = ourB[y_0:y_1, x_0:x_1]; Es = E[y_0:y_1, x_0:x_1]
lum = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY).astype(np.float32)
lines = np.clip((200 - lum) / 120.0, 0, 1)                    # 1 = dark line
lines_dil = cv2.dilate((lines > 0.3).astype(np.uint8), np.ones((5, 5), np.uint8))
light = cv2.inpaint(sub, ((Es > 0) | (lines_dil > 0)).astype(np.uint8), 7, cv2.INPAINT_TELEA)   # colour without lines
ln = cv2.inpaint((lines * 255).astype(np.uint8), Es, 9, cv2.INPAINT_NS).astype(np.float32) / 255
ln = np.where(Es > 0, np.clip((ln - 0.55) / 0.15, 0, 1), 0)    # only confident bridges
fill = light.astype(np.float32) * (1 - ln[..., None]) + np.array([4, 4, 31], np.float32) * ln[..., None]
base = ourB.copy()
near_skin = np.abs(fill - skin_c[None, None]).max(-1) < 22
fill = np.where((near_skin & (ln < 0.05))[..., None], skin_c[None, None], fill)   # flat skin where it is skin
base[y_0:y_1, x_0:x_1] = np.where(Es[..., None] > 0, fill, sub).astype(np.uint8)
# --- 2) author's features, flattened to our palette ---------------------------------------
skin_our = np.median(ourB[1550:1650, 1700:2000].reshape(-1, 3), 0); skin_src = np.median(S[1550:1650, 1700:2000].reshape(-1, 3), 0)
Sc = np.clip(S.astype(np.float32) * (skin_our / np.maximum(skin_src, 1)), 0, 255)
paste = ps['eye'][0] | ps['eye'][1] | ps['brow']
n_, lab_, st_, _ = cv2.connectedComponentsWithStats(paste)
for i in range(1, n_):
    if st_[i, 4] < 2500: paste[lab_ == i] = 0
paste = paste | ps['mouth'] | ps['lid']
irisS = ps['iris'][0] | ps['iris'][1]
up = 2; ya, yb, xa, xb = 1100, 1850, 1250, 2450
def upz(x): return cv2.resize(x, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
reg = Sc[ya:yb, xa:xb]
# (a) strokes: dark vs light by luminance, smoothed
lum = cv2.cvtColor(reg.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
skin_l = cv2.cvtColor(skin_our[None, None].astype(np.uint8), cv2.COLOR_BGR2GRAY)[0, 0]
dk = np.clip((skin_l - 40 - lum) / 45.0, 0, 1)                # 0 = skin, 1 = full stroke
eyez = (ps['eye'][0] | ps['eye'][1])[ya:yb, xa:xb] > 0
dk = np.where(eyez, np.clip((skin_l - 95 - lum) / 40.0, 0, 1), dk)   # around the eyes only the darkest lash pixels
dk2 = cv2.GaussianBlur(upz(dk), (0, 0), 1.4)
dk2 = np.clip((dk2 - 0.45) / 0.1, 0, 1)                       # crisp antialiased edge
# (b) iris bands: nearest of our iris colours, smoothed labels
ir = upz(irisS[ya:yb, xa:xb].astype(np.float32))
lab_r = cv2.cvtColor(reg.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32); lab_p = cv2.cvtColor(IRIS[None].astype(np.uint8), cv2.COLOR_BGR2LAB)[0].astype(np.float32)
oh = np.eye(len(IRIS), dtype=np.float32)[((lab_r[..., None, :] - lab_p[None, None]) ** 2).sum(-1).argmin(-1)]
oh = np.stack([cv2.GaussianBlur(upz(oh[..., k]), (0, 0), 5.0) for k in range(len(IRIS))], -1)
iris_col = IRIS[oh.argmax(-1)]
iris_a = np.clip((cv2.GaussianBlur(ir, (0, 0), 1.5) - 0.45) / 0.1, 0, 1)
# iris outline stroke, 5 px
edge = cv2.morphologyEx((ir > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(np.float32)
edge = np.clip((cv2.GaussianBlur(edge, (0, 0), 1.2) - 0.45) / 0.1, 0, 1)
baseU = upz(base[ya:yb, xa:xb].astype(np.float32))
col = baseU * (1 - iris_a[..., None]) + iris_col * iris_a[..., None]
stroke = np.maximum(dk2 * (1 - iris_a * (iris_col.sum(-1) > 200)), edge)   # strokes over skin; inside the iris only its dark band/outline
yy = (np.arange(ya * up, yb * up) / up)[:, None]
eyezU = upz(eyez.astype(np.float32)) > 0.5
below = np.zeros_like(eyezU)
gS = cv2.cvtColor(Sc.astype(np.uint8), cv2.COLOR_BGR2GRAY)
xsU = np.arange(xa * up, xb * up) / up
for e in (tL, tR):
    yt = np.full(len(xsU), 1e9)
    for j, xv in enumerate(xsU):
        if abs(xv - e[0]) >= 0.4 * ed: continue
        colm = gS[int(e[1] - 0.45 * ed):int(e[1]), int(xv)] < 100
        if colm.any(): yt[j] = int(e[1] - 0.45 * ed) + np.argmax(colm)
    below |= (yy > (yt + 0.05 * ed)[None, :]) & (yy < e[1] + 0.3 * ed)                 # first ~30 px of the dark run = brow, the rest = eye
scol = np.where(below[..., None], np.array([22, 14, 66], np.float32), np.array([14, 9, 58], np.float32))   # reference: brows and lashes are dark red-brown   # lashes/lids in dark maroon like the reference
col = col * (1 - stroke[..., None]) + scol * stroke[..., None]
flat = cv2.resize(col, (xb - xa, yb - ya), interpolation=cv2.INTER_AREA)
np.save('paste_mask.npy', paste)
fm = cv2.GaussianBlur(paste[ya:yb, xa:xb].astype(np.float32), (0, 0), 1.0)[..., None]
out = base.astype(np.float32); out[ya:yb, xa:xb] = base[ya:yb, xa:xb] * (1 - fm) + flat * fm
R = H.copy(); R[..., :3] = np.clip(out, 0, 255).astype(np.uint8); cv2.imwrite(OUT, R)
def wb(x):
    al = x[..., 3:4] / 255.; return (x[..., :3] * al + 255 * (1 - al)).astype(np.uint8)
cv2.imwrite('dbg_cmp4.png', cv2.resize(np.hstack([wb(H)[1000:2050, 1200:2500], wb(R)[1000:2050, 1200:2500], S[1000:2050, 1200:2500]]), None, fx=0.38, fy=0.38, interpolation=cv2.INTER_AREA))
cv2.imwrite('dbg_zoom4.png', cv2.resize(wb(R)[1150:1800, 1300:2450], None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA))
print('done, scale %.3f' % s)
