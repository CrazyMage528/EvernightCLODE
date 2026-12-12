# Clean the author's face out of the CAD reference video: align every frame's face to frame 124 (pose 16) and take the median.
import sys, glob, numpy as np, cv2
sys.path.insert(0, '/home/claude/ovl'); from physm import eyes
FR = sorted(glob.glob('/home/claude/ref2/fr/r*.png'))
ref = cv2.imread(FR[124]); eL, eR = eyes(ref)
c = ((eL + eR) / 2).astype(int); ed = np.linalg.norm(eR - eL)
# face box in the reference frame (eyes ~0.36 from top): covers brows .. chin, cheek to cheek
x0, x1 = int(c[0] - 1.25 * ed), int(c[0] + 1.25 * ed); y0, y1 = int(c[1] - 0.85 * ed), int(c[1] + 1.05 * ed)
def sim(L, R, cL, cR):
    d = R - L; cd = cR - cL; s = np.linalg.norm(cd) / np.linalg.norm(d); a = np.arctan2(cd[1], cd[0]) - np.arctan2(d[1], d[0])
    A = s * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); return np.c_[A, cL - A @ L]
g0 = cv2.cvtColor(ref[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
stack = []
for i, p in enumerate(FR):
    f = cv2.imread(p); e = eyes(f)
    if e is None: continue
    M = sim(e[0], e[1], eL, eR)
    w = cv2.warpAffine(f, M, (ref.shape[1], ref.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    g = cv2.cvtColor(w[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
    W = np.eye(2, 3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(g0, g, W, cv2.MOTION_EUCLIDEAN, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
    except cv2.error:
        continue
    if cc < 0.80: continue
    crop = cv2.warpAffine(w[y0:y1, x0:x1], W, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    stack.append(crop)
stack = np.array(stack); print('frames used', len(stack), 'of', len(FR), 'box', (x0, y0, x1, y1), 'eye dist', round(ed, 1))
med = np.median(stack, 0).astype(np.uint8)
cv2.imwrite('cad_face_median.png', med); cv2.imwrite('cad_face_single.png', ref[y0:y1, x0:x1])
np.save('cad_face_box.npy', np.array([x0, y0, x1, y1, eL[0], eL[1], eR[0], eR[1]]))
