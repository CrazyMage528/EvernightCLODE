# New leg drivers: thigh hangs on a hip pin on the torso and slides over a fixed pin in the base (hidden behind the seat).
import json, numpy as np, cv2, sys
auth = json.load(open('/home/claude/work/cad.json'))['drv']
C = json.load(open('/home/claude/work/cad_V5v.json'))
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
L = {l['id']: l for l in B['layers']}
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
def undm(M): return [float(M[0, 2]), float(M[1, 2]), float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))]
x = np.load('xD2.npy')                                     # left leg: hip (torso frame), base pin (world)
V = '/mnt/user-data/uploads/Фигурка-качалка/Слои_по_эталонам_v5/слои_PNG/'
def centroid_world(f):
    a = cv2.imread(V + f, -1)[..., 3] > 128; ys, xs = np.where(a); return np.array([xmin + xs.mean() / 25, ymax - ys.mean() / 25])
cL, cR = centroid_world('01_лист_нога_Л.png'), centroid_world('02_лист_нога_П.png'); xm = 0.5 * (cL[0] + cR[0])
T16a = Dm(auth['torso'][16])
hipL_w16 = (T16a @ np.r_[x[0], x[1], 1])[:2]; baseL = x[2:4]
mir = lambda p: np.array([2 * xm - p[0], p[1]])
geo = {'legLg': (np.r_[x[0], x[1]], baseL),
       'legR': ((np.linalg.inv(T16a) @ np.r_[mir(hipL_w16), 1])[:2], mir(baseL))}
def frame(hip_t, base, T):
    h = (T @ np.r_[hip_t, 1])[:2]; d = base - h; a = np.arctan2(d[1], d[0])
    return np.array([[np.cos(a), -np.sin(a), h[0]], [np.sin(a), np.cos(a), h[1]], [0, 0, 1.]])
out = json.loads(json.dumps(C))
for key, lid in (('legLg', 'лист_нога_Л'), ('legR', 'лист_нога_П')):
    hip_t, base = geo[key]; p16 = L[lid]['driver_pose_at_frame']
    B16 = frame(hip_t, base, T16a)
    new = [undm(frame(hip_t, base, Dm(C['drv']['torso'][i])) @ np.linalg.inv(B16) @ Dm(p16)) for i in range(54)]
    out['drv'][key] = new
    hw = (T16a @ np.r_[hip_t, 1])[:2]
    print(key, 'hip pin at pose 16 (world) %s, base pin %s' % (np.round(hw, 1), np.round(base, 1)))
json.dump(out, open(sys.argv[1], 'w'))
json.dump({k: [list(map(float, v[0])), list(map(float, v[1]))] for k, v in geo.items()}, open('leg_geo.json', 'w'))
