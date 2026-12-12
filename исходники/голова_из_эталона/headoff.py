# How far is our head from the author's head, frame by frame? ECC of our head (projected with the head driver) against the video.
import numpy as np, cv2
exec(open('extract.py').read().split('FR = list')[0])
hd = [L for L in LAY if L['name'].startswith('09')][0]
fists = [L for L in LAY if L['name'][:2] in ('10', '11', '07', '08')]
Hd = cv2.imread('/home/claude/face/head_ref_hair2.png', cv2.IMREAD_UNCHANGED)
res = []
for i in range(54):
    j = 108 + i
    f = cv2.imread('/home/claude/ref2/fr/r%03d.png' % (j + 1)); g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    T = canvas2ref(hd, i)
    w = cv2.warpAffine(Hd, T[:2], (1040, 1040), flags=cv2.INTER_AREA)
    a = w[..., 3]; ours = cv2.cvtColor(w[..., :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    ours = (ours * (a / 255.) + 230 * (1 - a / 255.)).astype(np.float32)
    m = cv2.dilate((a > 10).astype(np.uint8), np.ones((15, 15), np.uint8))
    for L in fists:
        fa = cv2.warpAffine(L['alpha'], canvas2ref(L, i)[:2], (1040, 1040)); m[cv2.dilate((fa > 60).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0] = 0
    m[int(np.argwhere(a > 10)[:, 0].max()) - 40:, :] = 0                  # drop the chin/collar strip
    E = np.eye(2, 3, dtype=np.float32)
    try:
        _, E = cv2.findTransformECC(cv2.GaussianBlur(ours, (0, 0), 1.5), cv2.GaussianBlur(g, (0, 0), 1.5), E, cv2.MOTION_AFFINE,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-5), m, 5)
    except cv2.error as e:
        print(i, "fail", str(e)[-200:]); continue
    # E maps ref coords -> ours coords (ECC warps the input). canvas correction: canvas pt -> where it should be
    E3 = h3(E); C = np.linalg.inv(T) @ np.linalg.inv(E3) @ T
    res.append(C); s = np.sqrt(abs(np.linalg.det(C[:2, :2]))); ang = np.degrees(np.arctan2(C[1, 0], C[0, 0]))
    ex = C @ np.array([1850, 1450, 1])
    print(i, 'scale %.3f rot %.2f eye-mid shift %.1f %.1f' % (s, ang, ex[0] - 1850, ex[1] - 1450), flush=True)
np.save('head_corr.npy', np.array(res))
