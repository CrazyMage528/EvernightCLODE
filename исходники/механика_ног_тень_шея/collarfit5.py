# Same mount (pivot on torso, head-carrier pin through a dress slot into a collar slot), now with the whole slot paths
# required to stay >= MARGIN mm inside their plates and the dress slot covered by the collar in every frame.
import numpy as np, json, cv2
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
exec(open('collarfit.py').read().split("best = []")[0])
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
V = '/home/claude/legmech/lay_band/'
al = lambda f: (cv2.imread(V + f, -1)[..., 3] > 128).astype(np.uint8)
dcol = cv2.distanceTransform(al('08_g_воротник.png'), cv2.DIST_L2, 5) / 25; ddr = cv2.distanceTransform(al('05_p_платье_wb.png'), cv2.DIST_L2, 5) / 25
def dep(m, W): return map_coordinates(m, [(ymax - W[:, 1]) * 25, (W[:, 0] - xmin) * 25], order=1, cval=-20.)
MARGIN = float(__import__('sys').argv[1]) if len(__import__('sys').argv) > 1 else 2.5
FR = fr[::2]
OUR = json.load(open('/home/claude/work/cad_V5legs.json'))['drv']
Po = lambda k, i: Dm(OUR[k][i]) @ np.linalg.inv(Dm(OUR[k][16]))
Pt = np.array([Po('torso', i) for i in FR]); Ph = np.array([Po('headN', i) for i in FR])
NECK = [(-2, 59), (4, 58), (10, 59)]; BODY = [(-15, 20), (5, 20), (-15, 35), (5, 35)]
tgt_neck = np.array([[(np.linalg.inv(P('headN', i)) @ Ms[i] @ np.r_[p, 1])[:2] for p in NECK] for i in FR])
tgt_body = np.array([[(Ms[i] @ np.r_[p, 1])[:2] for p in BODY] for i in FR])
WN = float(__import__('os').environ.get('WN', 2))
def fitres(x):
    Mc = collarM(x)
    n = np.array([[(np.linalg.inv(Ph[k]) @ Mc[k] @ np.r_[p, 1])[:2] for p in NECK] for k in range(len(FR))])
    b = np.array([[(Mc[k] @ np.r_[p, 1])[:2] for p in BODY] for k in range(len(FR))])
    return np.r_[WN * (n - tgt_neck).ravel(), (b - tgt_body).ravel()]
def collarM(x):
    p16, q16 = x[:2], x[2:4]; out = []
    for k in range(len(FR)):
        p = (Pt[k] @ np.r_[p16, 1])[:2]; q = (Ph[k] @ np.r_[q16, 1])[:2]
        ang = np.arctan2(*(q - p)[::-1]) - np.arctan2(*(q16 - p16)[::-1]); R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        Mm = np.eye(3); Mm[:2, :2] = R; Mm[:2, 2] = p - R @ p16; out.append(Mm)
    return np.array(out)
def penalties(x):
    Mc = collarM(x); q = np.einsum('kij,j->ki', Ph, np.r_[x[2:4], 1])
    sd = np.einsum('kij,kj->ki', np.linalg.inv(Pt), q)                       # dress slot (dress coords)
    sc = np.einsum('kij,kj->ki', np.linalg.inv(Mc), q)                       # collar slot (collar coords)
    cover = np.einsum('kij,mj->kmi', np.linalg.inv(Mc) @ Pt, sd).reshape(-1, 3)   # dress slot seen through the collar, every frame
    d = np.r_[dep(ddr, sd), dep(dcol, sc), dep(dcol, cover), dep(ddr, x[None, :2]) - 2, dep(dcol, x[None, :2]) - 2]
    return d
def res(x):
    d = penalties(x)
    return np.r_[fitres(x), 4 * np.maximum(0, MARGIN - d)]
best = None
G3 = json.load(open('collar_geo3.json'))['torso_headN']; x0 = np.r_[G3['pivot'], G3['pin']]
rng = np.random.default_rng(1)
for k in range(25):
    xs = x0 + (rng.normal(0, 3, 4) if k else 0)
    s = least_squares(res, xs, diff_step=1e-3)
    if best is None or s.cost < best.cost: best = s
x = best.x; r = fitres(x).reshape(-1, 2); dd = np.hypot(*r.T); pen = penalties(x)
print('MARGIN %.1f: mean %.2f max %.2f mm | pivot16 %s pin16 %s | min depths: dress slot %.1f, collar slot %.1f, cover %.1f' % (
    MARGIN, dd.mean(), dd.max(), np.round(x[:2], 2), np.round(x[2:], 2), pen[:len(FR)].min(), pen[len(FR):2 * len(FR)].min(), pen[2 * len(FR):-2].min()))
G3['pivot'], G3['pin'] = list(map(float, x[:2])), list(map(float, x[2:])); G3['mean'], G3['max'] = float(dd.mean()), float(dd.max()); G3['margin'] = MARGIN
json.dump({'torso_headN': G3}, open('collar_geo5_%g.json' % MARGIN, 'w'), indent=1)
