import numpy as np, cv2
Cm = np.load('/home/claude/full/head_Cmed.npy')
H = cv2.imread('/home/claude/face/head_ref_hair9c.png', -1); Hh, Ww = H.shape[:2]
z = np.load('/home/claude/face/never_seen8.npy').astype(np.uint8)
zc = cv2.warpAffine(z, Cm[:2], (Ww, Hh), flags=cv2.INTER_NEAREST)
np.save('zone_post.npy', zc > 0)
n, l, s, _ = cv2.connectedComponentsWithStats(zc)
for k in range(1, n):
    if s[k, 4] > 5000: print('zone', k, 'bbox x,y,w,h', s[k, :4], 'area', s[k, 4])
a = H[..., 3] > 128
gaps = (~a) & (cv2.morphologyEx(a.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))) > 0)
n2, l2, s2, _ = cv2.connectedComponentsWithStats(gaps.astype(np.uint8))
for k in range(1, n2):
    if s2[k, 4] > 3000: print('gap', k, s2[k, :4], s2[k, 4])
np.save('gaps.npy', gaps)
# GIF rest-pose frame -> canvas (post-correction)
A = np.load('/home/claude/gif/align2.npy', allow_pickle=True).item()
M = np.vstack([np.load('/home/claude/face/head_M.npy')[:2], [0, 0, 1]])
for p in ('g001.png',):
    Ag = np.vstack([A[p][0], [0, 0, 1]])
    T = Cm @ M @ np.diag([0.25, 0.25, 1]) @ Ag
    g = cv2.imread('/home/claude/gif/' + p)
    gw = cv2.warpAffine(g, T[:2], (Ww, Hh), flags=cv2.INTER_CUBIC, borderValue=(0, 255, 0))
    cv2.imwrite('gif_canvas.png', gw)
    v = gw.copy(); e = (cv2.cvtColor(H[..., :3], cv2.COLOR_BGR2GRAY) < 80) & a; v[e] = (255, 0, 0)
    cv2.imwrite('/tmp/gifchk.png', cv2.resize(v[300:2400, 700:3100], None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA))
