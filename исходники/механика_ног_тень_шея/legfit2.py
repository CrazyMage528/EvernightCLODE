# Refit each leg (hip pin on torso, fixed base pin, art rotation delta, paint shift s) with OUR torso motion
# so that the painted edge matches the CAD edge per frame: world angle, and position relative to the skirt (torso frame).
import numpy as np, json, sys
from scipy.optimize import least_squares
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
auth = json.load(open('/home/claude/work/cad.json'))['drv']; OUR = json.load(open('/home/claude/work/cad_V5legs.json'))['drv']
E16 = json.load(open('edge16_band.json')); G = json.load(open('leg_geo.json')); CAD = json.load(open('edge2.json'))['cad']
T16a = Dm(auth['torso'][16]); To = [Dm(OUR['torso'][i]) for i in range(54)]; Ta = [Dm(auth['torso'][i]) for i in range(54)]
import cv2
BB = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = BB['xmin'], BB['ymax']
def centroid(f):
    a = cv2.imread('/home/claude/legmech/lay_band/' + f, -1)[..., 3] > 128; ys, xs = np.where(a); return np.array([xmin + xs.mean() / 25, ymax - ys.mean() / 25])
CEN = {'legLg': centroid('01_лист_нога_Л.png'), 'legR': centroid('02_лист_нога_П.png')}
from scipy.ndimage import map_coordinates
DT = {k: cv2.distanceTransform((cv2.imread('/home/claude/legmech/lay_band/' + f, -1)[..., 3] > 128).astype(np.uint8), cv2.DIST_L2, 5) / 25 for k, f in (('legLg', '01_лист_нога_Л.png'), ('legR', '02_лист_нога_П.png'), ('dress', '05_p_платье_wb.png'))}
def depth(k, w): return float(map_coordinates(DT[k], [[(ymax - w[1]) * 25], [(w[0] - xmin) * 25]], order=1, cval=-10)[0])
PERP = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0
WANG, WPOS = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0, float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
def frame(hip_t, base, T):
    h = (T @ np.r_[hip_t, 1])[:2]; d = base - h; a = np.arctan2(d[1], d[0])
    return np.array([[np.cos(a), -np.sin(a), h[0]], [np.sin(a), np.cos(a), h[1]], [0, 0, 1.]])
rot = lambda M: np.degrees(np.arctan2(M[1, 0], M[0, 0]))
def predict(x, key):
    hip_t, base, dl, s = x[:2], x[2:4], x[4], x[5]
    e = E16[key]; pe = np.array(e['p']) + s * np.array(e['axis'])
    B16 = frame(hip_t, base, T16a); out = []
    for i in range(54):
        M = frame(hip_t, base, To[i]) @ np.linalg.inv(B16)
        out.append((e['ang'] + dl + rot(M), (M @ np.r_[pe, 1])[:2]))
    return out
def res(x, key, k):
    P = predict(x, key); r = []
    for i in range(54):
        c = CAD[i][k]
        if not c: continue
        Q = np.array(c['pts']); Q = Q[Q[:, 1] < 783.4 - 0.035 * Q[:, 0] - 4]          # boundary points, not where it runs along the seat
        if len(Q) < 8: continue
        qw = np.c_[(Q[:, 0] - 380) / 5, (730 - Q[:, 1]) / 5, np.ones(len(Q))].T
        qt = (np.linalg.inv(Ta[i]) @ qw)[:2]                                       # CAD boundary in the author's torso frame
        pt = (np.linalg.inv(To[i]) @ np.r_[P[i][1], 1])[:2]; ang_t = np.radians(P[i][0] - OUR['torso'][i][2])
        n = np.array([-np.sin(ang_t), np.cos(ang_t)])                              # normal of OUR edge line (our torso frame)
        d = n @ (qt - pt[:, None])
        r += [(P[i][0] - c['ang']) * WANG, float(np.median(d)) * WPOS]
    ax = np.array(E16[key]['axis']); nrm = np.array([-ax[1], ax[0]]); d = x[2:4] - CEN[key]
    hw = (T16a @ np.r_[x[:2], 1])[:2]
    r += [5 * max(0, 3.5 - depth(key, hw)), 5 * max(0, 3.0 - depth('dress', hw)), 5 * max(0, abs(nrm @ d) - PERP), 5 * max(0, x[3] + 16), 3 * max(0, abs(x[4]) - 12)]   # base pin near the leg's own axis, below the seat
    return np.array(r)
out = {}
for key, k in (('legLg', 0), ('legR', 1)):
    hip_t, base = np.array(G[key][0]), np.array(G[key][1])
    x0 = np.r_[hip_t, base, 0, 0]
    r0 = res(x0, key, k)[:-5].reshape(-1, 2)
    best = None
    for dh in ([0, 0], [3, 0], [-3, 0], [0, 3], [0, -3]):
        for db in ([0, 0], [2, 0], [-2, 0], [0, -6], [0, 6]):
            s = least_squares(res, np.r_[hip_t + dh, base + db, 0, 0], args=(key, k), loss='soft_l1', f_scale=3.0)
            if best is None or s.cost < best.cost: best = s
    r = best.fun[:-5].reshape(-1, 2)
    print('%s now:  angle err mean %.1f° max %.1f°, pos err mean %.2f max %.2f mm' % (key, np.abs(r0[:, 0]).mean() / WANG, np.abs(r0[:, 0]).max() / WANG, np.abs(r0[:, 1]).mean() / WPOS, np.abs(r0[:, 1]).max() / WPOS))
    ax = np.array(E16[key]['axis']); print('   base off-axis %.1f mm, along axis %.1f mm from centroid' % (np.array([-ax[1], ax[0]]) @ (best.x[2:4] - CEN[key]), ax @ (best.x[2:4] - CEN[key])))
    print('   hip depth: leg %.1f dress %.1f mm' % (depth(key, (T16a @ np.r_[best.x[:2], 1])[:2]), depth('dress', (T16a @ np.r_[best.x[:2], 1])[:2])))
    print('%s fit:  angle err mean %.1f° max %.1f°, pos err mean %.2f max %.2f mm | hip_t %s base %s delta %.1f° shift %.2f mm' % (key, np.abs(r[:, 0]).mean() / WANG, np.abs(r[:, 0]).max() / WANG, np.abs(r[:, 1]).mean() / WPOS, np.abs(r[:, 1]).max() / WPOS, np.round(best.x[:2], 2), np.round(best.x[2:4], 2), best.x[4], best.x[5]))
    out[key] = best.x.tolist()
json.dump(out, open('legfit_x.json', 'w'))
