# Where the head goes relative to the collar over the 54-frame cycle, drawn on the common canvas (collar held still).
# Outputs (canvas 3322x4380, RGBA):
#   hint_chin.png      : head's lower edge for every frame (colour = phase), thick line = rest pose (frame 16)
#   hint_neckzone.png  : the part of the neck that is visible in at least one frame (variant B), filled
import json, numpy as np, cv2
W = '/home/claude/work'
AF = json.load(open(W + '/afit_R.json')); DRV = {k: np.array(v, float) for k, v in json.load(open(W + '/cad_V5v.json'))['drv'].items()}
B = {l['id']: np.array(l['src_affine_to_canvas']) for l in json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json'))['layers']}
SIZE = {'g_воротник': ((894, 1677), (353, 663)), 'g_голова': ((1730, 1502), (1098, 953))}
def rot(a): c, s = np.cos(a), np.sin(a); return np.array([[c, -s], [s, c]])
def h3(M): return np.vstack([M, [0, 0, 1]])
def world(k, i):                                   # art px -> world mm at frame i
    f = AF[k]; (Ws, Hs), (Wt, Ht) = SIZE[k]; fsc = Wt / Ws; d = DRV[f['parent'][2:]][i]
    a0 = np.radians(d[2]); c = d[:2] + rot(a0) @ np.array([f['x'], f['y']]); a = np.radians(f['a']) + a0
    A = rot(a) @ np.diag([f['sx'] * fsc, -f['sy'] * fsc]); b = c - A @ np.array([Ws / 2, Hs / 2])
    return h3(np.c_[A, b])
Hc, Cc = h3(B['g_голова']), h3(B['g_воротник'])
def M(i):                                          # head as drawn on canvas -> where it is at frame i, collar held still
    return Cc @ np.linalg.inv(world('g_воротник', i)) @ world('g_голова', i) @ np.linalg.inv(Hc)
m16 = M(16); print('frame-16 offset vs canvas: shift %.1f px, rot %.2f deg' % (np.linalg.norm(m16[:2, 2] + m16[:2, :2] @ [1850, 1990] - [1850, 1990]), np.degrees(np.arctan2(m16[1, 0], m16[0, 0]))))
head = cv2.imread('/home/claude/v2in/head_nostub.png', cv2.IMREAD_UNCHANGED)[..., 3]
col = cv2.imread('/home/claude/v2in/col_B.png', cv2.IMREAD_UNCHANGED)[..., 3] > 128
neck = cv2.imread('/home/claude/v2in/neck_canvas.png', cv2.IMREAD_UNCHANGED)[..., 3] > 128
Hh, Ww = head.shape
# region of interest around the neck (keeps the drawing readable)
X0, X1, Y0, Y1 = 1350, 2350, 1750, 2300
roi = np.zeros((Hh, Ww), bool); roi[Y0:Y1, X0:X1] = True
chin = np.zeros((Hh, Ww, 4), np.uint8); zone = np.zeros((Hh, Ww), bool); lift = []
for i in [k for k in range(54) if k != 16] + [16]:
    Mi = M(i)
    hm = cv2.warpAffine(head, Mi[:2], (Ww, Hh), flags=cv2.INTER_LINEAR) > 128
    zone |= neck & ~hm & ~col
    # lower edge of the head inside the roi: boundary pixels of the mask
    e = (hm & ~cv2.erode(hm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)) & roi
    ph = i / 54.0; colr = cv2.cvtColor(np.uint8([[[int(ph * 170), 220, 230]]]), cv2.COLOR_HSV2BGR)[0, 0]
    ee = cv2.dilate(e.astype(np.uint8), np.ones((5, 5), np.uint8) if i == 16 else np.ones((2, 2), np.uint8)) > 0
    if i == 16: colr = np.array([0, 0, 0])
    chin[ee, :3] = colr; chin[ee, 3] = 255 if i == 16 else 170
    p = Mi[:2] @ [1850, 1987, 1]; lift.append(p)
lift = np.array(lift)[np.argsort([k for k in range(54) if k != 16] + [16])]; print('chin centre point travel: x %.0f..%.0f  y %.0f..%.0f px (25 px = 1 mm)' % (lift[:, 0].min(), lift[:, 0].max(), lift[:, 1].min(), lift[:, 1].max()))
cv2.imwrite('/home/claude/v2in/hint_chin.png', chin)
z = np.zeros((Hh, Ww, 4), np.uint8); z[zone] = (60, 200, 60, 150); cv2.imwrite('/home/claude/v2in/hint_neckzone.png', z)
ys, xs = np.where(zone); print('visible neck zone bbox x %d..%d y %d..%d' % (xs.min(), xs.max(), ys.min(), ys.max()))
np.save('/home/claude/v2in/chin_lift.npy', lift)
