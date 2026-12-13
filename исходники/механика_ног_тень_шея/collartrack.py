# How does the author's collar move relative to the head? Track the collar (white V + brooch) in the clean CAD frames with ECC
import numpy as np, cv2, json
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
W2R = np.array([[5, 0, 380], [0, -5, 730], [0, 0, 1.]]); R2W = np.linalg.inv(W2R)
ours = json.load(open('/home/claude/work/cad_V5legs.json'))['drv']; auth = json.load(open('/home/claude/work/cad.json'))['drv']
t = cv2.cvtColor(cv2.imread('ref54/r16.png'), cv2.COLOR_BGR2GRAY).astype(np.float32)
# collar template region around the brooch / V collar at frame 16 (render px): find via our collar driver -> use a box under the chin
M16 = W2R @ Dm(ours['armR'][16]) @ R2W
mask = np.zeros(t.shape, np.uint8); cv2.rectangle(mask, (300, 440), (470, 520), 255, -1)
res = []
for i in range(54):
    f = cv2.cvtColor(cv2.imread('ref54/r%02d.png' % i), cv2.COLOR_BGR2GRAY).astype(np.float32)
    # initial guess: move with our armR driver from frame 16
    G = W2R @ Dm(ours['armR'][i]) @ np.linalg.inv(Dm(ours['armR'][16])) @ R2W
    E = G[:2].astype(np.float32)
    try: cc, E = cv2.findTransformECC(cv2.GaussianBlur(t, (0, 0), 1.2), cv2.GaussianBlur(f, (0, 0), 1.2), E, cv2.MOTION_EUCLIDEAN, (3, 200, 1e-6), mask, 3)
    except cv2.error: res.append(None); continue
    Mw = R2W @ np.vstack([E, [0, 0, 1]]) @ W2R                       # collar motion 16 -> i in world
    ang = np.degrees(np.arctan2(Mw[1, 0], Mw[0, 0]))
    res.append((i, cc, ang, Mw))
def rel_angle(drv, key, i): return drv[key][i][2] - drv[key][16][2]
print('frame  CADcollar  armR(ours)  headN(ours/author)  torso')
A = []
for r in res:
    if r is None: continue
    i, cc, ang, Mw = r
    A.append((i, ang, rel_angle(ours, 'armR', i), rel_angle(ours, 'headN', i), rel_angle(auth, 'headN', i), rel_angle(ours, 'torso', i), cc))
A = np.array(A)
for row in A[::4]: print('%3d   %+6.1f     %+6.1f      %+6.1f / %+6.1f       %+6.1f   cc %.2f' % tuple(row))
print('collar - head rotation in CAD: %.1f..%.1f deg (range %.1f);  ours armR - headN: %.1f..%.1f (range %.1f)' % (
    (A[:, 1] - A[:, 4]).min(), (A[:, 1] - A[:, 4]).max(), np.ptp(A[:, 1] - A[:, 4]), (A[:, 2] - A[:, 3]).min(), (A[:, 2] - A[:, 3]).max(), np.ptp(A[:, 2] - A[:, 3])))
np.save('collar_ang.npy', A)
