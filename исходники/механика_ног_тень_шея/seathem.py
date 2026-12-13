# 1) the author's seat top edge (static) as a line; 2) hem height at the thighs: CAD vs our render, per frame
import numpy as np, cv2, json
fr = [cv2.cvtColor(cv2.imread('ref54/r%02d.png' % i), cv2.COLOR_BGR2GRAY).astype(int) for i in range(54)]
pts = []
for x in range(40, 720, 10):
    ys = []
    for g in fr:
        col = g[745:800, x]; d = np.diff(col)
        k = int(np.argmin(d)); 
        if d[k] < -25: ys.append(745 + k + 1)
    if len(ys) > 20: pts.append((x, np.median(ys), np.std(ys)))
P = np.array(pts); keep = P[:, 2] < 1.5                       # static edge only (legs/dress move, the seat does not)
a, b = np.polyfit(P[keep, 0], P[keep, 1], 1)
r = P[keep, 1] - (a * P[keep, 0] + b)
print('seat top edge (render px): y = %.4f*x + %.1f   (%d columns, rms %.2f px); tilt %.2f deg' % (a, b, keep.sum(), r.std(), np.degrees(np.arctan(a))))
for X in (250, 300, 380, 450): print('  at render x=%d (world x %.0f mm): CAD seat y=%.1f px = world %.2f mm; ours y=780 = -10.00 mm' % (X, (X - 380) / 5, a * X + b, (730 - (a * X + b)) / 5))
json.dump({'a': a, 'b': b}, open('seat_line.json', 'w'))
# hem: lowest dark outline of the skirt above the thighs, columns 240..470, CAD vs ours
def hem(img_gray, x, top=600, bot=790):
    col = img_gray[top:bot, x]; dark = np.where(col < 80)[0]
    return None
