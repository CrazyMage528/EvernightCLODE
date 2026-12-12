# Global head alignment of every 2nd GIF-video frame to the author's head (crop x4 space): SIFT on half-size frames + RANSAC similarity,
# then affine ECC over the whole head (bangs/face). Keeps the score so deformed poses can be judged later per region.
import numpy as np, cv2, glob
T = cv2.imread('/home/claude/fist/cad_head6_x4.png')
n5 = np.load('/home/claude/fist/n5.npy'); hole4 = cv2.resize((n5 < 3).astype(np.uint8), (T.shape[1], T.shape[0]), interpolation=cv2.INTER_NEAREST)
tm = np.zeros(T.shape[:2], np.uint8); cv2.ellipse(tm, (1080, 800), (760, 640), 0, 0, 360, 255, -1)
tm[cv2.dilate(hole4, np.ones((61, 61), np.uint8)) > 0] = 0
sift = cv2.SIFT_create(4000)
Th = cv2.resize(T, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA); tmh = cv2.resize(tm, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_NEAREST)
kT, dT = sift.detectAndCompute(cv2.cvtColor(Th, cv2.COLOR_BGR2GRAY), tmh)
bf = cv2.BFMatcher(); out = {}
g0 = cv2.cvtColor(Th, cv2.COLOR_BGR2GRAY).astype(np.float32)
for p in sorted(glob.glob('g*.png'))[::2]:
    f = cv2.imread(p); fh = cv2.resize(f, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    kF, dF = sift.detectAndCompute(cv2.cvtColor(fh, cv2.COLOR_BGR2GRAY), None)
    ms = [m for m, n in bf.knnMatch(dT, dF, k=2) if m.distance < 0.8 * n.distance]
    if len(ms) < 20: continue
    src = np.float32([kF[m.trainIdx].pt for m in ms]); dst = np.float32([kT[m.queryIdx].pt for m in ms])
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=4)
    if M is None: continue
    w = cv2.warpAffine(fh, M, (Th.shape[1], Th.shape[0]), flags=cv2.INTER_AREA, borderValue=(0, 255, 0))
    E = np.eye(2, 3, dtype=np.float32)
    try: cc, E = cv2.findTransformECC(g0, cv2.cvtColor(w, cv2.COLOR_BGR2GRAY).astype(np.float32), E, cv2.MOTION_AFFINE, (3, 80, 1e-5), tmh, 5)
    except cv2.error: cc = -1
    # full chain: GIF full-res px -> crop x4 px : S2 * inv(E) * M * S_half
    Mh = np.vstack([M, [0, 0, 1]]); Ei = np.linalg.inv(np.vstack([E, [0, 0, 1]]))
    full = np.diag([2, 2, 1.]) @ Ei @ Mh @ np.diag([0.5, 0.5, 1.])
    out[p] = (full[:2], float(cc))
    print(p, 'ecc %.3f' % cc, flush=True)
np.save('align2.npy', out, allow_pickle=True)
