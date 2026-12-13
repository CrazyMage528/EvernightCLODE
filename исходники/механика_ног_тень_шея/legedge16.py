# Painted shadow edge on each leg layer at pose 16 (canvas) -> world line (point, angle); leg axis direction
import numpy as np, cv2, json, sys
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
def edge16(path):
    im = cv2.imread(path, -1); b, g, r = [im[..., k].astype(int) for k in range(3)]; al = im[..., 3]
    rb = r - b; lum = (r + g + b) / 3; cream = (al > 250) & (lum > 215) & (rb < 35); salmon = (al > 250) & (rb > 45)
    ys, xs = np.where(al > 128); P = np.c_[xs, ys].astype(float); mu = P.mean(0)
    w_, v_ = np.linalg.eigh(np.cov((P - mu).T)); ax = v_[:, np.argmax(w_)]; ax = ax if ax[1] < 0 else -ax      # canvas dir pointing up the leg
    pts = []
    for x in range(xs.min() + 60, xs.max() - 60, 4):
        col = np.where(al[:, x] > 250)[0]
        if len(col) < 50: continue
        y = col.max() - 40; n = 0
        while y > col.min() and cream[y, x]: y -= 1; n += 1
        if n > 100 and salmon[y - 12:y - 4, x].all(): pts.append((x, y))
    pts = np.array(pts, float); k, c = np.polyfit(pts[:, 0], pts[:, 1], 1)
    keep = np.abs(pts[:, 1] - (k * pts[:, 0] + c)) < 15; k, c = np.polyfit(pts[keep, 0], pts[keep, 1], 1)
    xm = pts[keep, 0].mean(); pe = np.array([xmin + xm / 25, ymax - (k * xm + c) / 25])
    return dict(p=pe.tolist(), ang=float(-np.degrees(np.arctan(k))), axis=[float(ax[0]), float(-ax[1])], x0=float(xmin + pts[keep, 0].min() / 25), x1=float(xmin + pts[keep, 0].max() / 25))
d = sys.argv[1]
res = {k: edge16(d + f) for k, f in (('legLg', '01_лист_нога_Л.png'), ('legR', '02_лист_нога_П.png'))}
print(json.dumps(res, indent=0)); json.dump(res, open(sys.argv[2], 'w'))
