# Where is the author's chin relative to ours, frame by frame (render px)?
import numpy as np, cv2
exec(open('extract.py').read().split('FR = list')[0])
hd = [L for L in LAY if L['name'].startswith('09')][0]
H5 = cv2.imread('/home/claude/face/head_ref_hair5.png', -1)
# our chin contour in canvas: lowest dark line of the face skin between x 1650..2150 (post-correction layer)
a = H5[..., 3] > 128; g = cv2.cvtColor(H5[..., :3], cv2.COLOR_BGR2GRAY)
chin = np.zeros(a.shape, np.uint8)
for x in range(1700, 2150, 2):
    ys = np.where(a[:, x] & (g[:, x] < 90))[0]; ys = ys[(ys > 1750) & (ys < 2050)]
    if len(ys): chin[ys.max() - 25:ys.max() + 5, x - 1:x + 2] = 1
res = []
for i in range(54):
    f = cv2.cvtColor(cv2.imread('/home/claude/ref2/fr/r%03d.png' % (108 + i + 1)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    T = canvas2ref(hd, i)
    w = cv2.warpAffine(H5, T[:2], (1040, 1040), flags=cv2.INTER_AREA); al = w[..., 3:4] / 255.
    o = (cv2.cvtColor(w[..., :3], cv2.COLOR_BGR2GRAY)[..., None] * al + 235 * (1 - al))[..., 0].astype(np.float32)
    m = cv2.dilate(cv2.warpAffine(chin * 255, T[:2], (1040, 1040)), np.ones((9, 9), np.uint8))
    E = np.eye(2, 3, dtype=np.float32)
    try:
        _, E = cv2.findTransformECC(cv2.GaussianBlur(o, (0, 0), 1.2), cv2.GaussianBlur(f, (0, 0), 1.2), E, cv2.MOTION_TRANSLATION,
                                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), m, 1)
    except cv2.error: print(i, 'fail'); continue
    res.append((i, E[0, 2] / 1.15274, E[1, 2] / 1.15274))
r = np.array(res); print('chin offset (render px, +y = author lower): median dx %.1f dy %.1f, sd %.1f %.1f' % (np.median(r[:, 1]), np.median(r[:, 2]), r[:, 1].std(), r[:, 2].std()))
for row in r[::3]: print('%2d %6.1f %6.1f' % tuple(row))
