# Does the thigh top peek out beside the skirt anywhere in the cycle? (leg visible where the skirt is above it in the same column)
import json, numpy as np, cv2
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
L = {l['id']: l for l in B['layers']}
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
Cw = np.array([[25, 0, -xmin * 25], [0, -25, ymax * 25], [0, 0, 1.]]); Rw = np.array([[5, 0, 380], [0, -5, 730], [0, 0, 1.]])
V = '/mnt/user-data/uploads/Фигурка-качалка/Слои_по_эталонам_v5/слои_PNG/'
A = {k: (cv2.imread(V + f, -1)[..., 3] > 128).astype(np.uint8) for k, f in (('d', '05_p_платье_wb.png'), ('l', '01_лист_нога_Л.png'), ('r', '02_лист_нога_П.png'))}
def warp(a, M): return cv2.warpAffine(a, (Rw @ M @ np.linalg.inv(Cw))[:2], (760, 960), flags=cv2.INTER_NEAREST)
for name, f in (('v5', '/home/claude/work/cad_V5v.json'), ('new', '/home/claude/work/cad_V5legs.json')):
    D = json.load(open(f))['drv']; tot = {'l': 0, 'r': 0}; worst = {'l': (0, 0), 'r': (0, 0)}
    for i in range(54):
        d = warp(A['d'], Dm(D['torso'][i]) @ np.linalg.inv(Dm(L['p_платье_wb']['driver_pose_at_frame'])))
        low = np.where(d.any(0), 959 - np.argmax(d[::-1], 0), -1)          # lowest skirt pixel per column
        for k, lid, dk in (('l', 'лист_нога_Л', 'legLg'), ('r', 'лист_нога_П', 'legR')):
            g = warp(A[k], Dm(D[dk][i]) @ np.linalg.inv(Dm(L[lid]['driver_pose_at_frame'])))
            yy = np.arange(960)[:, None]
            peek = (g > 0) & (d == 0) & (yy < low[None, :] - 2) & (yy < 780)
            n = int(peek.sum()); tot[k] += n
            if n > worst[k][1]: worst[k] = (i, n)
    print(name, 'thigh visible beside the skirt, total render px over the cycle: left %d (worst frame %d: %d px), right %d (worst frame %d: %d px)' % (tot['l'], *worst['l'], tot['r'], *worst['r']))
