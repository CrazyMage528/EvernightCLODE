# New collar driver: pivot on the torso + pin on the head riding in a slot of the collar (fit to the author's collar)
import numpy as np, json, sys
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
def undm(M): return [float(M[0, 2]), float(M[1, 2]), float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))]
auth = json.load(open('/home/claude/work/cad.json'))['drv']; C = json.load(open(sys.argv[1]))
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); L = {l['id']: l for l in B['layers']}
G = json.load(open(sys.argv[3] if len(sys.argv) > 3 else '/home/claude/legmech/collar_geo4_2.5.json'))['torso_headN']; p16 = np.array(G['pivot']); q16 = np.array(G['pin'])           # from collarfit.py (pivot on torso, pin on headN), author pose 16
pc = L['g_воротник']['driver_pose_at_frame']
drv = []
for i in range(54):
    Pt = Dm(C['drv']['torso'][i]) @ np.linalg.inv(Dm(auth['torso'][16])); Ph = Dm(C['drv']['headN'][i]) @ np.linalg.inv(Dm(auth['headN'][16]))
    p = (Pt @ np.r_[p16, 1])[:2]; q = (Ph @ np.r_[q16, 1])[:2]
    ang = np.arctan2(*(q - p)[::-1]) - np.arctan2(*(q16 - p16)[::-1]); R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    Mm = np.eye(3); Mm[:2, :2] = R; Mm[:2, 2] = p - R @ p16
    drv.append(undm(Mm @ Dm(pc)))
    if i == 0: d0 = np.linalg.norm(q - p)
C['drv']['collar'] = drv
dd = []
for i in range(54):
    Pt = Dm(C['drv']['torso'][i]) @ np.linalg.inv(Dm(auth['torso'][16])); Ph = Dm(C['drv']['headN'][i]) @ np.linalg.inv(Dm(auth['headN'][16]))
    dd.append(np.linalg.norm((Ph @ np.r_[q16, 1])[:2] - (Pt @ np.r_[p16, 1])[:2]))
print('pivot->pin distance %.1f..%.1f mm (slot %.1f mm)' % (min(dd), max(dd), max(dd) - min(dd)))
json.dump(C, open(sys.argv[2], 'w'))
