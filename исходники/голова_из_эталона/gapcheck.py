import cv2, numpy as np, sys
d = sys.argv[1]; tot = 0; worst = (0, 0)
for i in range(54):
    a = cv2.imread('/home/claude/work/frFC/f%02d.png' % i, -1)[..., 3]; n = cv2.imread('/home/claude/work/%s/f%02d.png' % (d, i), -1)[..., 3]
    h = ((n < 128) & (a >= 128)).astype(np.uint8); n_, l, st, _ = cv2.connectedComponentsWithStats(h)
    if n_ < 2: continue
    big = 1 + np.argmax(st[1:, 4]); s = int(st[1:, 4].sum() - st[big, 4]); tot += s
    if s > worst[1]: worst = (i, s)
print(d, 'small-gap px total', tot, 'worst frame', worst)
