# Leg drivers from the refit geometry (hip pin in torso frame, base pin in world), on top of a given CAD json
import json, numpy as np, sys
auth = json.load(open('/home/claude/work/cad.json'))['drv']
C = json.load(open(sys.argv[1])); X = json.load(open(sys.argv[2]))
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); L = {l['id']: l for l in B['layers']}
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
def undm(M): return [float(M[0, 2]), float(M[1, 2]), float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))]
def frame(hip_t, base, T):
    h = (T @ np.r_[hip_t, 1])[:2]; d = base - h; a = np.arctan2(d[1], d[0])
    return np.array([[np.cos(a), -np.sin(a), h[0]], [np.sin(a), np.cos(a), h[1]], [0, 0, 1.]])
T16a = Dm(auth['torso'][16]); geo = {}
for key, lid in (('legLg', 'лист_нога_Л'), ('legR', 'лист_нога_П')):
    x = np.array(X[key]); hip_t, base = x[:2], x[2:4]; p16 = L[lid]['driver_pose_at_frame']
    B16 = frame(hip_t, base, T16a)
    C['drv'][key] = [undm(frame(hip_t, base, Dm(C['drv']['torso'][i])) @ np.linalg.inv(B16) @ Dm(p16)) for i in range(54)]
    # slot: base pin position in the leg plate (pose-16 coords) over the cycle
    sl = np.array([(B16 @ np.linalg.inv(frame(hip_t, base, Dm(C['drv']['torso'][i]))) @ np.r_[base, 1])[:2] for i in range(54)])
    hw = (T16a @ np.r_[hip_t, 1])[:2]
    geo[key] = dict(hip_torso=hip_t.tolist(), hip_world16=hw.tolist(), base=base.tolist(), art_rot_deg=float(x[4]), paint_shift_mm=float(x[5]),
                    slot_from=sl[np.argmin(sl[:, 1])].tolist(), slot_to=sl[np.argmax(sl[:, 1])].tolist(), slot_len=float(np.ptp(np.linalg.norm(sl - hw, axis=1))))
    print(key, 'hip pose16 %s base %s slot %.1f mm' % (np.round(hw, 1), np.round(base, 1), geo[key]['slot_len']))
json.dump(C, open(sys.argv[3], 'w')); json.dump(geo, open(sys.argv[4], 'w'), indent=1)
