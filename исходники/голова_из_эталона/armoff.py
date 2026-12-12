# Same measurement for the collar: where does the author's collar sit relative to ours (driver armR)?
import numpy as np, cv2, sys
exec(open('extract.py').read().split('FR = list')[0])
name = sys.argv[1] if len(sys.argv) > 1 else '08'
SRCI = {'10': '/home/claude/layers/out/слои_PNG/10_g_рука_Л.png', '11': '/home/claude/layers/out/слои_PNG/11_g_рука_П.png', '09': '/home/claude/face/head_ref_hair7.png', '08': '/home/claude/v2in/col_B.png', 'шея': '/home/claude/v2in/neck_canvas.png'}
for L in LAY:
    if L['name'].startswith('09'): L['alpha'] = cv2.imread(SRCI['09'], -1)[..., 3]
P = [L for L in LAY if L['name'].startswith(name)][0]; k = LAY.index(P)
img = cv2.imread(SRCI[name], -1)
res = []
for i in range(54):
    f = cv2.imread('/home/claude/ref2/fr/r%03d.png' % (108 + i + 1)); g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    top = np.full((1040, 1040), -1, np.int16)
    for n, L in enumerate(LAY):
        a = cv2.warpAffine(L['alpha'], canvas2ref(L, i)[:2], (1040, 1040)); top[a > 128] = n
    T = canvas2ref(P, i)
    w = cv2.warpAffine(img, T[:2], (1040, 1040), flags=cv2.INTER_AREA); a = w[..., 3:4] / 255.
    o = (cv2.cvtColor(w[..., :3], cv2.COLOR_BGR2GRAY)[..., None] * a + 230 * (1 - a))[..., 0].astype(np.float32)
    m = cv2.erode((top == k).astype(np.uint8), np.ones((7, 7), np.uint8))
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    E = np.eye(2, 3, dtype=np.float32)
    try:
        _, E = cv2.findTransformECC(cv2.GaussianBlur(o, (0, 0), 1.5), cv2.GaussianBlur(g, (0, 0), 1.5), E, cv2.MOTION_EUCLIDEAN,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), m, 5)
    except cv2.error: print(i, 'fail'); continue
    C = np.linalg.inv(T) @ h3(E) @ T; res.append(C)
Cs = np.array(res); P0 = np.array([float(sys.argv[2]), float(sys.argv[3]), 1.])
d = np.array([(c @ P0)[:2] - P0[:2] for c in Cs]); th = np.degrees([np.arctan2(c[1, 0], c[0, 0]) for c in Cs])
print(name, 'n', len(Cs), 'shift at neck (canvas px) median %.1f %.1f  sd %.1f %.1f | rot median %.2f sd %.2f' % (*np.median(d, 0), *d.std(0), np.median(th), th.std()))
for j in range(0, len(Cs), 4): print('  %5.1f %5.1f %5.2f' % (d[j, 0], d[j, 1], th[j]))
np.save(f'corr_{name}.npy', Cs)
