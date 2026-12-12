# Author's head from the CAD video, aligned per frame (eyes + ECC), with the fists masked out per frame
# using our fist layers projected into the video (camera and motion are known). Median only over frames where a pixel is uncovered.
import sys, glob, json, numpy as np, cv2, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/claude/ovl'); from physm import eyes
exec(open('/home/claude/full/extract.py').read().split('FR = list')[0])
FISTS = [l for l in LAY if l['name'] in ('10_g_рука_Л', '11_g_рука_П')]
FRN = sorted(glob.glob('/home/claude/ref2/fr/r*.png'))
ref = cv2.imread(FRN[124]); eL, eR = eyes(ref)
x0, y0, x1, y1 = 290, 90, 830, 510
g0 = cv2.cvtColor(ref[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
msk = np.zeros(g0.shape, np.uint8); cv2.ellipse(msk, (560 - x0, 290 - y0), (190, 160), 0, 0, 360, 255, -1)
stack, masks = [], []
for j, p in enumerate(FRN):
    f = cv2.imread(p); e = eyes(f)
    if e is None: continue
    d = e[1] - e[0]; cd = eR - eL; s = np.linalg.norm(cd) / np.linalg.norm(d); a = np.arctan2(cd[1], cd[0]) - np.arctan2(d[1], d[0])
    A = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); M = np.c_[A, eL - A @ e[0]]
    cov = np.zeros((1040, 1040), np.uint8)
    for L in FISTS: cov |= (cv2.warpAffine(L['alpha'], canvas2ref(L, j % 54)[:2], (1040, 1040)) > 60).astype(np.uint8)
    cov = cv2.dilate(cov, np.ones((19, 19), np.uint8)) * 255
    w = cv2.warpAffine(f, M, (1040, 1040), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    wc = cv2.warpAffine(cov, M, (1040, 1040), flags=cv2.INTER_NEAREST)
    g = cv2.cvtColor(w[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    W = np.eye(2, 3, dtype=np.float32)
    try: cc, W = cv2.findTransformECC(g0, g, W, cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), cv2.bitwise_and(msk, 255 - wc[y0:y1, x0:x1]), 5)
    except cv2.error: continue
    if cc < 0.85: continue
    stack.append(cv2.warpAffine(w[y0:y1, x0:x1], W, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
    masks.append(cv2.warpAffine(wc[y0:y1, x0:x1], W, (x1 - x0, y1 - y0), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) == 0)
st = np.array(stack).astype(np.float32); vm = np.array(masks)
print('frames', len(st))
st[~vm] = np.nan
n = vm.sum(0); med = np.nanmedian(st, 0)
plain = np.median(np.array(stack), 0)
out = np.where((n >= 6)[..., None], np.nan_to_num(med), plain)
cv2.imwrite('/home/claude/face/cad_head_robust2.png', np.clip(out, 0, 255).astype(np.uint8)); np.save('/home/claude/face/cad_head_n2.npy', n)
v = np.clip(out, 0, 255).astype(np.uint8).copy(); v[n < 6] = (255, 0, 255)
cv2.imwrite('/tmp/hr2.png', np.hstack([cv2.imread('/home/claude/face/cad_head_robust.png'), v]))
