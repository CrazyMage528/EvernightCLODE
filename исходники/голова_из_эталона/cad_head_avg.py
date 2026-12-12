# Whole author's head (hair, clips, flower) from the CAD video: align frames on the head, median over frames.
import sys, glob, numpy as np, cv2
sys.path.insert(0, '/home/claude/ovl'); from physm import eyes
FR = sorted(glob.glob('/home/claude/ref2/fr/r*.png'))
ref = cv2.imread(FR[124]); eL, eR = eyes(ref)
x0, y0, x1, y1 = 290, 90, 830, 510
def sim(L, R, cL, cR):
    d = R - L; cd = cR - cL; s = np.linalg.norm(cd) / np.linalg.norm(d); a = np.arctan2(cd[1], cd[0]) - np.arctan2(d[1], d[0])
    A = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); return np.c_[A, cL - A @ eL * 0 + (cL - A @ L) * 1 - cL + cL]
g0 = cv2.cvtColor(ref[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
msk = np.zeros(g0.shape, np.uint8); cv2.ellipse(msk, (560 - x0, 290 - y0), (190, 160), 0, 0, 360, 255, -1)
stack = []
for p in FR:
    f = cv2.imread(p); e = eyes(f)
    if e is None: continue
    d = e[1] - e[0]; cd = eR - eL; s = np.linalg.norm(cd) / np.linalg.norm(d); a = np.arctan2(cd[1], cd[0]) - np.arctan2(d[1], d[0])
    A = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); M = np.c_[A, eL - A @ e[0]]
    w = cv2.warpAffine(f, M, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    g = cv2.cvtColor(w[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    W = np.eye(2, 3, dtype=np.float32)
    try: cc, W = cv2.findTransformECC(g0, g, W, cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), msk, 5)
    except cv2.error: continue
    if cc < 0.85: continue
    stack.append(cv2.warpAffine(w[y0:y1, x0:x1], W, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE))
stack = np.array(stack); print('frames', len(stack))
cv2.imwrite('cad_head_median.png', np.median(stack, 0).astype(np.uint8))
np.save('cad_head_stack.npy', stack)
np.save('cad_head_box.npy', np.array([x0, y0, x1, y1, eL[0], eL[1], eR[0], eR[1]]))
