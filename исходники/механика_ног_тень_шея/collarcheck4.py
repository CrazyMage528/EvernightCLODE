# Collar rotation per frame (ECC initialised from a known motion, frames with cc>0.85 kept): CAD vs our versions
import numpy as np, cv2, json
W2R = np.array([[5, 0, 380], [0, -5, 730], [0, 0, 1.]]); R2W = np.linalg.inv(W2R)
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
auth = json.load(open('/home/claude/work/cad.json'))['drv']
def track(load, init):
    t = cv2.GaussianBlur(cv2.cvtColor(load(16), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
    mask = np.zeros(t.shape, np.uint8); cv2.rectangle(mask, (300, 440), (470, 520), 255, -1); out = []
    for i in range(54):
        f = cv2.GaussianBlur(cv2.cvtColor(load(i), cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.2)
        E = (W2R @ init(i) @ R2W)[:2].astype(np.float32)
        try: cc, E = cv2.findTransformECC(t, f, E, cv2.MOTION_EUCLIDEAN, (3, 200, 1e-6), mask, 3)
        except cv2.error: out.append(np.nan); continue
        Mw = R2W @ np.vstack([E, [0, 0, 1]]) @ W2R; out.append(np.degrees(np.arctan2(Mw[1, 0], Mw[0, 0])) if cc > 0.85 else np.nan)
    return np.array(out)
def ours(d):
    def f(i):
        im = cv2.imread(f'/home/claude/work/{d}/f%02d.png' % i, -1); a = im[..., 3:4] / 255.
        return (im[..., :3] * a + 220 * (1 - a)).astype(np.uint8)
    return f
rel = lambda D, k: (lambda i: Dm(D[k][i]) @ np.linalg.inv(Dm(D[k][16])))
cad = track(lambda i: cv2.imread('ref54/r%02d.png' % i), rel(auth, 'armR'))
V5 = json.load(open('/home/claude/work/cad_V5legs.json'))['drv']; V3 = json.load(open('/home/claude/work/cad_V5lc3.json'))['drv']
old = track(ours('frL5legs2'), rel(V5, 'armR')); new = track(ours('frL5c'), rel(V3, 'collar'))
head = np.array([p[2] for p in V5['headN']]); head -= head[16]
for n, v in (('CAD', cad), ('воротник на плече (было)', old), ('воротник: корпус + голова', new)):
    ok = ~np.isnan(v) & ~np.isnan(cad)
    print('%-27s n=%2d  поворот %+.1f..%+.1f°  голова отн. воротника %+.1f..%+.1f°  | от CAD: ср %.1f°, макс %.1f°' % (
        n, ok.sum(), np.nanmin(v), np.nanmax(v), np.nanmin(head - v), np.nanmax(head - v), np.abs(v - cad)[ok].mean(), np.abs(v - cad)[ok].max()))
np.save('collar_check4.npy', np.c_[cad, old, new, head])
