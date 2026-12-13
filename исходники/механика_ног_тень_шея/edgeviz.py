import numpy as np, cv2, json, sys
exec(open('edgeangle.py').read().split("out = {}")[0])
srcs = sys.argv[1].split(','); frames = [int(v) for v in sys.argv[2].split(',')]; outp = sys.argv[3]
rows = []
for i in frames:
    tiles = []
    for s in srcs:
        im = load(s, i).copy()
        for e in fit(im):
            if not e: continue
            a = -np.tan(np.radians(e['ang'])); x0, x1 = e['x0'] - 8, e['x1'] + 8
            cv2.line(im, (int(x0), int(e['yc'] + a * (x0 - e['xc']))), (int(x1), int(e['yc'] + a * (x1 - e['xc']))), (0, 200, 0), 2, cv2.LINE_AA)
            cv2.putText(im, '%+.0f' % e['ang'], (int(e['xc']) - 20, 795), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 120, 0), 2)
        t = im[640:805, 200:540]; cv2.putText(t, '%s f%d' % (s, i), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1); tiles.append(t)
    rows.append(np.hstack(tiles))
cv2.imwrite(outp, np.vstack(rows))
