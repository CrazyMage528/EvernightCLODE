# Leg side-outline angles below the shadow edge, to see if the painted edge is rigid on the leg (edge - outline = const).
import numpy as np, cv2, sys, json
exec(open('edgeangle.py').read().split("out = {}")[0])
def outlines(img, e):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(int); Lp, Rp = [], []
    for y in range(int(e['yc']) + 4, int(seat(e['xc'])) - 6):
        xc = int(e['xc'] + (y - e['yc']) * 0)  # start from the edge centre column
        row = g[y]
        l = [x for x in range(xc, xc - 75, -1) if row[x] < 100]; r = [x for x in range(xc, xc + 75) if row[x] < 100]
        if l: Lp.append((y, l[0]))
        if r: Rp.append((y, r[0]))
    def ang(P):
        if len(P) < 8: return np.nan
        P = np.array(P, float); k, b = np.polyfit(P[:, 0], P[:, 1], 1)     # x = k y + b
        return float(np.degrees(np.arctan(k)))                              # + = top leans left (render x decreases going up)
    return ang(Lp), ang(Rp)
res = {}
for src in sys.argv[1:]:
    A = []
    for i in range(54):
        im = load(src, i); E = fit(im); row = []
        for e in E: row.append([e['ang'], *outlines(im, e)] if e else [np.nan] * 3)
        A.append(row)
    A = np.array(A); res[src] = A
    np.save('legaxis_%s.npy' % src, A)
for side, k in (('L', 0), ('R', 1)):
    print('== leg', side, ' columns: frame | per source: edge, left-outline, right-outline, edge+leftoutline')
    for i in range(0, 54, 3):
        print('%2d ' % i + ' | '.join('%6.1f %6.1f %6.1f %6.1f' % (*res[s][i, k], res[s][i, k, 0] + res[s][i, k, 1]) for s in res))
