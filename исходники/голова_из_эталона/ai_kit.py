import numpy as np, cv2, json, os
OUT = '/mnt/user-data/outputs/aikit'
Cm = np.load('/home/claude/full/head_Cmed.npy')
H = cv2.imread('/home/claude/face/head_ref_hair9c.png', -1); Hh, Ww = H.shape[:2]
a = H[..., 3:4] / 255.
src = (H[..., :3] * a + np.array((0, 255, 0)) * (1 - a)).astype(np.uint8)            # layer on pure green #00FF00
gif = cv2.imread('gif_canvas.png')
R8 = cv2.warpAffine(cv2.imread('/home/claude/face/ref_head_canvas8.png'), Cm[:2], (Ww, Hh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
zone = np.load('zone_post.npy').astype(np.uint8); gaps = np.load('gaps.npy').astype(np.uint8)
n, l, s, _ = cv2.connectedComponentsWithStats(zone)
near = cv2.dilate((H[..., 3] > 0).astype(np.uint8), np.ones((121, 121), np.uint8)) > 0
regions = {'L_кулак_слева': (650, 1000, 1200), 'R_кулак_справа': (2000, 1150, 1100)}
frames = {}
for name, (x0, y0, S) in regions.items():
    d = f'{OUT}/{name}'; os.makedirs(d + '/сюда_результат', exist_ok=True)
    m = np.zeros((Hh, Ww), np.uint8)
    for k in range(1, n):
        if s[k, 4] > 5000 and x0 <= s[k, 0] + s[k, 2] // 2 < x0 + S: m |= (l == k).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (141, 141)))
    if name.startswith('L'): m |= cv2.dilate(gaps, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    m = ((m > 0) & near).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
    crop = lambda im: cv2.resize(im[y0:y0 + S, x0:x0 + S], (1024, 1024), interpolation=cv2.INTER_AREA)
    mc = (crop(m) > 127).astype(np.uint8) * 255
    sc = crop(src)
    cv2.imwrite(f'{d}/01_исходник.png', sc)
    mag = sc.copy(); mag[mc > 0] = (255, 0, 255); cv2.imwrite(f'{d}/01b_исходник_зона_пурпурная.png', mag)
    cv2.imwrite(f'{d}/02_эталон_гиф_автора.png', crop(gif))
    cv2.imwrite(f'{d}/03_маска.png', mc)
    cv2.imwrite(f'{d}/04_эталон_CAD.png', crop(R8))
    pv = sc.copy(); pv[mc > 0] = (pv[mc > 0] * 0.5 + np.array((0, 0, 255)) * 0.5).astype(np.uint8); cv2.imwrite(f'{d}/05_где_правка.png', pv)
    frames[name] = dict(x0=x0, y0=y0, size_canvas=S, size_image=1024, canvas=[Ww, Hh], layer='09_g_голова.png (холст 3322x4380)')
    json.dump(frames[name], open(f'{d}/рамка.json', 'w'), ensure_ascii=False, indent=1)
    print(name, 'mask share %.2f' % (mc > 0).mean())
