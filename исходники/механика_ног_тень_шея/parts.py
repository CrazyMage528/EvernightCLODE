import json, numpy as np, cv2, sys
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
A = json.load(open('/home/claude/work/cad.json'))['drv']; O = json.load(open('/home/claude/work/cad_V7.json'))['drv']
def ld(s, i):
    if s == 'cad': return cv2.imread('/home/claude/legmech/ref54/r%02d.png' % i)
    im = cv2.imread('/home/claude/work/%s/f%02d.png' % (s, i), -1); a = im[..., 3:4] / 255.; return (im[..., :3] * a + 235 * (1 - a)).astype(np.uint8)
def stab(s, i, drv, c, half, scale):
    D = A if s == 'cad' else O
    k = drv
    M = Dm(D[k][i]) @ np.linalg.inv(Dm(A[k][16]))
    w = M @ np.r_[c, 1]; X, Y = 380 + 5 * w[0], 730 - 5 * w[1]; ang = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
    R = cv2.getRotationMatrix2D((X, Y), -ang, scale); R[:, 2] += np.array([half[0] * scale - X, half[1] * scale - Y])
    return cv2.warpAffine(ld(s, i), R, (int(2 * half[0] * scale), int(2 * half[1] * scale)), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
if __name__ == '__main__':
    drv, cx, cy, hx, hy, sc, frames, out, srcs = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6]), sys.argv[7], sys.argv[8], (sys.argv[9] if len(sys.argv) > 9 else 'cad,frV9')
    cols = []
    for i in [int(v) for v in frames.split(',')]:
        t = []
        for s in srcs.split(','):
            im = stab(s, i, drv, np.array([cx, cy]), (hx * 5, hy * 5), sc); cv2.putText(im, '%s %d' % ('CAD' if s == 'cad' else s, i), (3, 13), 0, 0.42, (0, 0, 255), 1); t.append(im)
        cols.append(np.vstack(t))
    cv2.imwrite(out, np.hstack(cols))
