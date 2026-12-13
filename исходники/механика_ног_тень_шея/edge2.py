# Robust shadow boundary: per column, lowest pixel of the salmon region above the seat (soft threshold), across the whole leg width.
import numpy as np, cv2, json, sys
exec(open('edgeangle.py').read().split("out = {}")[0])
def cols(img, x0, x1):
    b, g, r = [img[..., k].astype(int) for k in range(3)]; rb = r - b; lum = (r + g + b) / 3
    sal = (rb > 38) & (lum > 140); skin = (lum > 200) & (rb < 38)
    pts = []
    for x in range(int(x0), int(x1)):
        y = int(seat(x)) - 1
        while y > int(seat(x)) - 20 and not skin[y, x] and not sal[y, x]: y -= 1
        n = 0
        while y > 600 and skin[y, x]: y -= 1; n += 1
        if sal[y - 3:y + 1, x].all(): pts.append((x, y + 0.5, n))
    return np.array(pts)
def leg_span(img, e):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(int); y = int(e['yc']) + 3; row = g[y]
    l = [x for x in range(int(e['xc']), int(e['xc']) - 90, -1) if row[x] < 100]; r = [x for x in range(int(e['xc']), int(e['xc']) + 90) if row[x] < 100]
    return (l[0] + 5 if l else e['x0']), (r[0] - 5 if r else e['x1'])
if __name__ == '__main__':
    out = {}
    for src in sys.argv[1:]:
        rows = []
        for i in range(54):
            im = load(src, i); E = fit(im); rr = []
            for e in E:
                if not e: rr.append(None); continue
                x0, x1 = leg_span(im, e); P = cols(im, x0, x1)
                if len(P) < 10: rr.append(None); continue
                k, c = np.polyfit(P[:, 0], P[:, 1], 1)
                rr.append(dict(ang=float(-np.degrees(np.arctan(k))), x0=float(x0), x1=float(x1), pts=P[:, :2].tolist(), n_short=int((P[:, 2] < 6).sum())))
            rows.append(rr)
        out[src] = rows
        for k, side in ((0, 'L'), (1, 'R')):
            a = np.array([r[k]['ang'] if r[k] else np.nan for r in rows])
            print('%-7s %s full-width edge angle every 3rd: %s' % (src, side, np.round(a[::3], 0)))
    json.dump(out, open('edge2.json', 'w'))
