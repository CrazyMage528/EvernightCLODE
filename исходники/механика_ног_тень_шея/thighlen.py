# Visible thigh length (hem outline bottom -> seat/stand top), same detector on the CAD frames and on our renders
import numpy as np, cv2, json
SL = json.load(open('seat_line.json'))
def visible(img, x, seat_y):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[:, x].astype(int)
    ys = np.arange(640, int(seat_y) - 3)
    dark = g[ys] < 90
    # hem outline = the lowest dark run that has white frill (light) right above it
    last = None
    for k in range(3, len(ys)):
        if dark[k] and not dark[k - 1] and g[ys[k] - 3] > 200: last = ys[k]
    if last is None: return np.nan
    while last + 1 < seat_y and g[last + 1] < 90: last += 1           # bottom of that outline
    return (seat_y - last) / 5
T = json.load(open('track.json'))['L']
def run(load, seat):
    out = []
    for i in range(54):
        img = load(i); o = T[i]
        xs = [int(o['kx'] * 770 + o['bx'])] if o else [300]
        v = [visible(img, x, seat(x)) for x in xs]
        out.append(np.nanmean(v) if not all(np.isnan(v)) else np.nan)
    return np.array(out)
def ours(d):
    def f(i):
        im = cv2.imread(f'/home/claude/work/{d}/f%02d.png' % i, -1); a = im[..., 3:4] / 255.
        return (im[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
    return f
cad = run(lambda i: cv2.imread('ref54/r%02d.png' % i), lambda x: SL['a'] * x + SL['b'])
old = run(ours('frL5legs'), lambda x: 779)
new = run(ours('frL5legs2'), lambda x: SL['a'] * x + SL['b'])
for n, v in (('CAD автора', cad), ('ровная подставка', old), ('подставка как у автора', new)):
    print('%-24s видимое бедро %.1f..%.1f мм, среднее %.1f   | ' % (n, np.nanmin(v), np.nanmax(v), np.nanmean(v)) + ' '.join('%4.1f' % v[i] for i in range(0, 54, 4)))
print('среднее отличие от CAD: ровная %+.1f мм, как у автора %+.1f мм' % (np.nanmean(old - cad), np.nanmean(new - cad)))
