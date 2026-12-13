import cv2, numpy as np, json, sys
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
auth = json.load(open('/home/claude/work/cad.json'))['drv']; OUR = json.load(open('/home/claude/work/cad_V6.json'))['drv']
P0 = np.array([5.0, 60.0, 1])                                   # neck point at pose 16 (world)
def ld(s, i):
    if s == 'cad': return cv2.imread('ref54/r%02d.png' % i)
    im = cv2.imread('/home/claude/work/%s/f%02d.png' % (s, i), -1); a = im[..., 3:4] / 255.; return (im[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
def crop(s, i, D):
    w = Dm(D['headN'][i]) @ np.linalg.inv(Dm(auth['headN'][16])) @ P0; X, Y = 380 + 5 * w[0], 730 - 5 * w[1]
    ang = D['headN'][i][2] - auth['headN'][16][2]
    M = cv2.getRotationMatrix2D((X, Y), -ang, 3.0); M[:, 2] += np.array([150 - X, 90 - Y])     # head-stabilised, 3x
    return cv2.warpAffine(ld(s, i), M, (300, 180), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
frames = [int(v) for v in sys.argv[1].split(',')]; srcs = sys.argv[2].split(',')
rows = []
for i in frames:
    t = [crop(s, i, auth if s == 'cad' else OUR) for s in srcs]
    for k, s in enumerate(srcs): cv2.putText(t[k], '%s f%d' % (s, i), (4, 14), 0, 0.45, (0, 0, 255), 1)
    rows.append(np.hstack(t))
cv2.imwrite(sys.argv[3], np.vstack(rows))
