import json, numpy as np, cv2, sys
D = json.load(open('/home/claude/fig/out/fig_fusion.json'))
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
S = 4; W, H = 130 * S, 200 * S; X0, Y1 = -65, 130
cols = {'leg': (180, 190, 250), 'hair': (200, 170, 240), 'dress': (70, 60, 60), 'white': (240, 240, 240), 'dark': (60, 60, 70), 'wall': (225, 225, 225), 'box': (170, 190, 205)}
def to(pts, M):
    P = np.array([(M @ np.r_[v, 1])[:2] for v in pts]); return np.round(np.c_[(P[:, 0] - X0) * S, (Y1 - P[:, 1]) * S] * 8).astype(np.int32)
imgs = []
for f in [int(v) for v in sys.argv[1].split(',')]:
    im = np.full((H, W, 3), 255, np.uint8)
    for name, p in sorted(D['parts'].items(), key=lambda kv: kv[1]['z']):
        M = Dm(D['pose'][name][f]) if p['driver'] else np.eye(3)
        for q in p['polys']:
            rings = [to(q['ext'], M)] + [to(h, M) for h in q['holes']]
            cv2.fillPoly(im, rings, cols[p['kind']], cv2.LINE_AA, 3); cv2.polylines(im, rings, True, (0, 0, 0), 1, cv2.LINE_AA, 3)
    for pn in D['pins']:
        own = pn['own']; M = Dm(D['pose'][own][f]) if D['parts'][own]['driver'] else np.eye(3); w = M @ np.r_[pn['pt'], 1]
        cv2.circle(im, (int((w[0] - X0) * S), int((Y1 - w[1]) * S)), 4, (0, 0, 255), -1)
    cv2.putText(im, 'frame %d' % f, (8, 20), 0, 0.6, (0, 0, 255), 2); imgs.append(im)
cv2.imwrite(sys.argv[2], np.hstack(imgs))
