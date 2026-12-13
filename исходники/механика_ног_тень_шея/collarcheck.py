# Same collar tracker on our renders: collar rotation per frame vs the CAD collar
import numpy as np, cv2, json
W2R = np.array([[5, 0, 380], [0, -5, 730], [0, 0, 1.]]); R2W = np.linalg.inv(W2R)
def track(load):
    t = cv2.cvtColor(load(16), cv2.COLOR_BGR2GRAY).astype(np.float32)
    mask = np.zeros(t.shape, np.uint8); cv2.rectangle(mask, (300, 440), (470, 520), 255, -1); out = []
    E0 = np.eye(2, 3, dtype=np.float32)
    for i in range(54):
        f = cv2.cvtColor(load(i), cv2.COLOR_BGR2GRAY).astype(np.float32)
        try: cc, E = cv2.findTransformECC(cv2.GaussianBlur(t, (0, 0), 1.2), cv2.GaussianBlur(f, (0, 0), 1.2), E0.copy(), cv2.MOTION_EUCLIDEAN, (3, 200, 1e-6), mask, 3)
        except cv2.error: out.append(np.nan); continue
        Mw = R2W @ np.vstack([E, [0, 0, 1]]) @ W2R; out.append(np.degrees(np.arctan2(Mw[1, 0], Mw[0, 0])))
    return np.array(out)
def ours(d):
    def f(i):
        im = cv2.imread(f'/home/claude/work/{d}/f%02d.png' % i, -1); a = im[..., 3:4] / 255.
        return (im[..., :3] * a + 220 * (1 - a)).astype(np.uint8)
    return f
cad = track(lambda i: cv2.imread('ref54/r%02d.png' % i)); old = track(ours('frL5legs2')); new = track(ours('frL5lc'))
head = np.array([p[2] for p in json.load(open('/home/claude/work/cad_V5v.json'))['drv']['headN']]); head -= head[16]
for n, v in (('CAD', cad), ('воротник на плече (сейчас)', old), ('воротник: корпус + голова', new)):
    d = v - head
    print('%-28s поворот воротника %+.1f..%+.1f°;  голова относительно воротника %+.1f..%+.1f° | отличие от CAD: ср %.1f°, макс %.1f°' % (
        n, np.nanmin(v), np.nanmax(v), np.nanmin(-d), np.nanmax(-d), np.nanmean(np.abs(v - cad)), np.nanmax(np.abs(v - cad))))
