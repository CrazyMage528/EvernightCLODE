# Geometry only (no paint): distance from the skirt hem down to a fixed point on the viewer's-left thigh, per frame,
# for: the author's thigh as tracked in the CAD video, our v5 motion, the new leg mechanics.
import json, numpy as np, cv2
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
L = {l['id']: l for l in B['layers']}
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
Cw = np.array([[25, 0, -xmin * 25], [0, -25, ymax * 25], [0, 0, 1.]])          # world mm -> canvas px
Rw = np.array([[5, 0, 380], [0, -5, 730], [0, 0, 1.]])                         # world mm -> render px
dress = (cv2.imread('/mnt/user-data/uploads/Фигурка-качалка/Слои_по_эталонам_v5/слои_PNG/05_p_платье_wb.png', -1)[..., 3] > 128).astype(np.uint8)
T = json.load(open('track.json'))['L']
def w(X, Y): return np.array([(X - 380) / 5, (730 - Y) / 5])
E16 = [w(o['kx'] * o['edge'] + o['bx'], o['edge']) for o in T if o and o['i'] == 16][0]
ax16 = [np.array([o['kx'], -1.]) / np.hypot(o['kx'], 1) for o in T if o and o['i'] == 16][0]
auth = json.load(open('/home/claude/work/cad.json'))['drv']
def band(drv, i, P_world=None, ax_world=None):
    Mt = Dm(drv['torso'][i]) @ np.linalg.inv(Dm(L['p_платье_wb']['driver_pose_at_frame']))
    dw = cv2.warpAffine(dress, (Rw @ Mt @ np.linalg.inv(Cw))[:2], (760, 960), flags=cv2.INTER_NEAREST)
    if P_world is None:
        Ml = Dm(drv['legLg'][i]) @ np.linalg.inv(Dm(L['лист_нога_Л']['driver_pose_at_frame']))
        P_world = (Ml @ np.r_[E16, 1])[:2]; ax_world = Ml[:2, :2] @ ax16
    p = Rw @ np.r_[P_world, 1]; u = (Rw[:2, :2] @ ax_world); u /= np.linalg.norm(u)
    for s in np.arange(0, 150, 0.5):                     # march up the leg (against its down direction) to the skirt
        q = p[:2] - u * s
        if dw[int(round(q[1])), int(round(q[0]))]: return s / 5
    return np.nan
new = json.load(open('/home/claude/work/cad_V5legs.json'))['drv']; old = json.load(open('/home/claude/work/cad_V5v.json'))['drv']
cad = []
for o in T:
    if o and o['edge'] is not None:
        cad.append((o['i'], band(auth, o['i'], w(o['kx'] * o['edge'] + o['bx'], o['edge']), np.array([o['kx'], -1.]) / np.hypot(o['kx'], 1))))
cad = dict(cad)
rows = {'CAD автора (замер по видео)': [cad.get(i, np.nan) for i in range(54)],
        'наше движение v5': [band(old, i) for i in range(54)], 'новая механика ног': [band(new, i) for i in range(54)]}
for k, v in rows.items():
    v = np.array(v); print('%-28s %4.1f .. %4.1f mm (ход %.1f)  | ' % (k, np.nanmin(v), np.nanmax(v), np.nanmax(v) - np.nanmin(v)) + ' '.join('%4.1f' % v[i] for i in range(0, 54, 3)))
np.save('bandgeo.npy', rows, allow_pickle=True)
