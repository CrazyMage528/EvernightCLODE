import numpy as np, cv2, json
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
A = json.load(open('/home/claude/work/cad.json'))['drv']; O = json.load(open('/home/claude/work/cad_V7.json'))['drv']
Cw = np.array([[25, 0, -xmin * 25], [0, -25, ymax * 25], [0, 0, 1.]]); Rw = np.array([[5, 0, 380], [0, -5, 730], [0, 0, 1.]])
acc = np.zeros((4380, 3322), np.float32); perframe = []
for i in range(54):
    v = cv2.imread('/home/claude/work/frV9/f%02d.png' % i, -1)[..., 3]
    tr = (v < 128).astype(np.uint8); n, lab = cv2.connectedComponents(tr, connectivity=4)
    border = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])); holes = ((~np.isin(lab, list(border))) & (tr > 0)).astype(np.uint8)
    near = np.zeros_like(holes)
    for k, p in (('fistL', (-28, 66)), ('fistR', (38, 68))):
        w = Rw @ Dm(O[k][i]) @ np.linalg.inv(Dm(A[k][16])) @ np.r_[p, 1]
        cv2.circle(near, (int(w[0]), int(w[1])), 80, 1, -1)
    holes &= near
    H = Dm(O['headN'][i]) @ np.linalg.inv(Dm(A['headN'][16]))
    M = Rw @ H @ np.linalg.inv(Cw)
    back = cv2.warpAffine(holes * 255, M[:2], (3322, 4380), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR)
    acc = np.maximum(acc, back); perframe.append(holes.sum() / 25)
print('background near fists per frame (mm²): max %.1f; frames with >2 mm²: %s' % (max(perframe), [i for i, a in enumerate(perframe) if a > 2]))
m = (acc > 60).astype(np.uint8)
n, lab, st, _ = cv2.connectedComponentsWithStats(m)
for k in range(1, n):
    x, y, w, h, a = st[k]
    if a > 200: print('region in head coords: x %.1f..%.1f mm, y %.1f..%.1f mm, area %.1f mm²' % (xmin + x / 25, xmin + (x + w) / 25, ymax - (y + h) / 25, ymax - y / 25, a / 625))
cv2.imwrite('/tmp/hairgap_mask.png', m * 255); np.save('/tmp/hairgap_perframe.npy', np.array(perframe))
head = cv2.imread('/home/claude/legmech/lay_v9/09_g_голова.png', -1); al = head[..., 3:4] / 255.; vis = (head[..., :3] * al + 255 * (1 - al)).astype(np.uint8)
vis[m > 0] = (0.3 * vis[m > 0] + 0.7 * np.array([0, 0, 255])).astype(np.uint8)
y0, y1 = int((ymax - 95) * 25), int((ymax - 50) * 25); x0, x1 = int((-45 - xmin) * 25), int((55 - xmin) * 25)
cv2.imwrite('/tmp/hairgap_on_head.png', cv2.resize(vis[y0:y1, x0:x1], None, fx=0.32, fy=0.32, interpolation=cv2.INTER_AREA))
