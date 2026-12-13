import cv2, numpy as np, sys
def ld(s, i, bg=255):
    if s == 'cad': return cv2.imread('/home/claude/legmech/ref54/r%02d.png' % i)
    im = cv2.imread('/home/claude/work/%s/f%02d.png' % (s, i), -1); a = im[..., 3:4] / 255.; return (im[..., :3] * a + bg * (1 - a)).astype(np.uint8)
frames = [int(v) for v in sys.argv[1].split(',')]; y0, y1, x0, x1 = [int(v) for v in sys.argv[2].split(',')]; sc = float(sys.argv[3]); out = sys.argv[4]
rows = []
for i in frames:
    t = []
    for s in ('cad', 'frV9'):
        c = cv2.resize(ld(s, i)[y0:y1, x0:x1], None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        cv2.putText(c, '%s %d' % ('CAD' if s == 'cad' else 'v5', i), (4, 16), 0, 0.5, (0, 0, 255), 1); t.append(c)
    rows.append(np.hstack(t))
cv2.imwrite(out, np.vstack(rows) if len(rows) <= 4 else np.vstack([np.hstack(rows[k:k + 2]) if k + 1 < len(rows) else np.hstack([rows[k], rows[k] * 0 + 255]) for k in range(0, len(rows), 2)]))
