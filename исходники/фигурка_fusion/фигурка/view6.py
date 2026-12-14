# 2D sheet: art plates (grey), carriers (blue), magnets (red), holes, bosses, at pose 16 and in a few frames
import numpy as np, pickle, cv2, sys
sys.path.insert(0, '/home/claude/fig')
from shapely import affinity
from motion import motions, SEAT
import json
G = pickle.load(open('/home/claude/fig/out6/geo6.pkl', 'rb'))
X = json.load(open('/home/claude/legmech/legfit2_x.json'))
import numpy as np
legs = {'legL': (np.array(X['legLg'][:2]), np.array(X['legLg'][2:4])), 'legR': (np.array(X['legR'][:2]), np.array(X['legR'][2:4]))}
M = motions(legs)
tf = lambda g, m: affinity.affine_transform(g, [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[0, 2], m[1, 2]])
K = 6
def draw(im, g, col, fill=True, th=1):
    for q in getattr(g, 'geoms', [g]):
        if q.is_empty: continue
        rings = [q.exterior] + list(q.interiors)
        pts = [np.round(np.c_[(np.array(r.coords)[:, 0] + 70) * K, (100 - np.array(r.coords)[:, 1]) * K] * 4).astype(np.int32) for r in rings]
        if fill:
            m = np.zeros(im.shape[:2], np.uint8); cv2.fillPoly(m, pts, 255, cv2.LINE_AA, shift=2)
            a = (m[..., None] / 255.) * 0.55; im[:] = (im * (1 - a) + np.array(col) * a).astype(np.uint8)
        cv2.polylines(im, pts, True, col, th, cv2.LINE_AA, shift=2)
order = sorted(G['SLOT'], key=lambda p: G['SLOT'][p])
tiles = []
for i in (16, 0, 27):
    im = np.full((int(170 * K), int(140 * K), 3), 255, np.uint8)
    for p in order:
        draw(im, tf(G['SKIN'][p], M[p][i]), (190, 190, 190))
    for p in order:
        draw(im, tf(G['CARF'][p], M[p][i]), (200, 120, 40), True, 2)
        for m in G['MAG'][p]:
            c = (M[p][i] @ np.r_[m, 1])[:2]; cv2.circle(im, (int((c[0] + 70) * K), int((100 - c[1]) * K)), int(2.5 * K), (40, 40, 220), -1, cv2.LINE_AA)
    for pd in G['pads']: draw(im, pd, (60, 160, 60), True, 2)
    y = lambda x: (100 - SEAT(x)) * K
    cv2.line(im, (0, int(y(-70))), (im.shape[1], int(y(70))), (0, 150, 0), 1, cv2.LINE_AA)
    cv2.putText(im, 'frame %d' % i, (10, 30), 0, 0.9, (0, 0, 0), 2)
    tiles.append(im)
cv2.imwrite('/home/claude/fig/out6/carriers.jpg', cv2.resize(np.hstack(tiles), None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA))
