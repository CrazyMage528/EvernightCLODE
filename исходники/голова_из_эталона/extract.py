# Pull every part's texture out of the author's CAD video.
# Each part moves rigidly with a known driver, so for every frame we know where each canvas pixel of that part lands
# in the video. A pixel is taken only when that part is the topmost one there (ownership from the current layer stack).
import json, numpy as np, cv2, sys, os
OUT = '/home/claude/full'; os.makedirs(OUT + '/tex', exist_ok=True)
B = json.load(open('/home/claude/tzpack3/01_слои_v3/_привязка_слоёв_не_удалять.json'))
DRV = {k: np.array(v, float) for k, v in json.load(open('/home/claude/work/cad_V5v.json'))['drv'].items()}
SRC = {'09_g_голова.png': '/home/claude/face/head_ref_hair.png', '08_g_воротник.png': '/home/claude/v2in/col_B.png',
       'шея.png': '/home/claude/v2in/neck_canvas.png'}
LAY = []
for l in B['layers']:
    p = SRC.get(l['file'], '/home/claude/layers/out/слои_PNG/' + l['file'])
    a = cv2.imread(p, cv2.IMREAD_UNCHANGED)[..., 3]
    LAY.append(dict(name=l['file'][:-4], drv=l['driver'], p16=np.array(l['driver_pose_at_frame']), alpha=a))
H, W = LAY[0]['alpha'].shape
xmin, ymax, R = B['xmin'], B['ymax'], B['px_per_mm']
K, X0, yP, cx, cy = 0.347, 655, 523.7178210678205, 395, 80
def h3(m): return np.vstack([m, [0, 0, 1]])
Cw = np.array([[R, 0, -xmin * R], [0, -R, ymax * R], [0, 0, 1]])           # world mm -> canvas px
Cam = np.array([[2 / K, 0, 2 * (X0 - cx)], [0, -2 / K, 2 * (yP - cy) - 20 / K], [0, 0, 1]])   # world mm -> video px
def Dm(p):                                                                   # driver local -> world
    a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1]])
def canvas2ref(L, i):
    return Cam @ Dm(DRV[L['drv']][i]) @ np.linalg.inv(Dm(L['p16'])) @ np.linalg.inv(Cw)
FR = list(range(108, 216))                                                   # two full cycles
LO = 4; S4 = np.array([[LO, 0, LO / 2 - 0.5], [0, LO, LO / 2 - 0.5], [0, 0, 1]])
# --- ownership maps in video space for each frame (topmost part, with a 2 px safety margin to other parts)
own = {}
for j in FR:
    i = j % 54; top = np.full((1040, 1040), -1, np.int16)
    for n, L in enumerate(LAY):
        a = cv2.warpAffine(L['alpha'], canvas2ref(L, i)[:2], (1040, 1040), flags=cv2.INTER_LINEAR)
        top[a > 128] = n
    own[j] = top
print('ownership done', flush=True)
for n, L in enumerate(LAY):
    al = cv2.dilate(L['alpha'], np.ones((81, 81), np.uint8))
    ys, xs = np.where(al[::LO, ::LO] > 0); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    stack = np.full((len(FR), h, w, 3), np.nan, np.float32); cnt = np.zeros((h, w), np.int16)
    for t, j in enumerate(FR):
        i = j % 54; f = cv2.imread('/home/claude/ref2/fr/r%03d.png' % (j + 1))
        M = canvas2ref(L, i) @ S4 @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]])
        rgb = cv2.warpAffine(f, M[:2], (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        mine = cv2.erode((own[j] == n).astype(np.uint8), np.ones((5, 5), np.uint8))
        m = cv2.warpAffine(mine * 255, M[:2], (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        stack[t][m] = rgb[m]; cnt += m
    med = np.nanmedian(stack, 0)
    med = np.nan_to_num(med, nan=0).astype(np.uint8)
    np.save(f'{OUT}/tex/{L["name"]}_box.npy', np.array([y0, y1, x0, x1]))
    cv2.imwrite(f'{OUT}/tex/{L["name"]}_med.png', med); cv2.imwrite(f'{OUT}/tex/{L["name"]}_cnt.png', np.clip(cnt * 255 // len(FR), 0, 255).astype(np.uint8))
    np.save(f'{OUT}/tex/{L["name"]}_stack.npy', stack.astype(np.float16))
    print(L['name'], 'box', (y0, y1, x0, x1), 'px with samples', int((cnt > 0).sum()), flush=True)
