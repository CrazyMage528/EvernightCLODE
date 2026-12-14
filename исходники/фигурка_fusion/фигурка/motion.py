# Part motions (pose-16 world -> frame i world) for the final version, with leg pin geometry as a parameter
import numpy as np, json
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); LB = {l['id']: l for l in B['layers']}
AUTH = json.load(open('/home/claude/work/cad.json'))['drv']; C7 = json.load(open('/home/claude/work/cad_V7.json'))['drv']
T16a = Dm(AUTH['torso'][16])
PART = {  # part: (driver key in cad_V7, binding layer id)
    'legL': ('legLg', 'лист_нога_Л'), 'legR': ('legR', 'лист_нога_П'), 'braidL': ('braidL', 'лист_коса_Л'), 'braidR': ('braidRm', 'лист_коса_П'),
    'dress': ('torso', 'p_платье_wb'), 'lens': ('armL', 'линза'), 'nakl': ('armR', 'накладка'), 'head': ('headN', 'g_голова'),
    'collar': ('collar', 'g_воротник'), 'fistL': ('fistL', 'g_рука_Л'), 'fistR': ('fistR', 'g_рука_П')}
Z = {'legL': 0, 'legR': 1, 'braidL': 2, 'braidR': 3, 'dress': 4, 'lens': 5, 'nakl': 6, 'head': 7, 'collar': 8, 'fistL': 9, 'fistR': 10}
SEAT = lambda x: -8.022 + 0.035 * x
def leg_frame(hip_t, base, T):
    h = (T @ np.r_[hip_t, 1])[:2]; d = np.asarray(base) - h; a = np.arctan2(d[1], d[0])
    return np.array([[np.cos(a), -np.sin(a), h[0]], [np.sin(a), np.cos(a), h[1]], [0, 0, 1.]])
def motions(legs=None):
    """legs: {'legL': (hip_t, base), 'legR': (hip_t, base)} or None (use cad_V7 legs). Returns {part: [M_i]}"""
    M = {}
    for p, (k, lid) in PART.items():
        p16 = LB[lid]['driver_pose_at_frame']
        if legs and p in legs:
            hip_t, base = legs[p]; B16 = leg_frame(hip_t, base, T16a)
            M[p] = [leg_frame(hip_t, base, Dm(C7['torso'][i])) @ np.linalg.inv(B16) for i in range(54)]
        else:
            M[p] = [Dm(C7[k][i]) @ np.linalg.inv(Dm(p16)) for i in range(54)]
    return M
def driver_poses(legs=None):
    """pose (x, y, deg) of each part's frame per frame, plus the part-local transform L = inv(Dm(p16)) (world16 -> local)"""
    out = {}
    for p, (k, lid) in PART.items():
        p16 = LB[lid]['driver_pose_at_frame']
        if legs and p in legs:
            hip_t, base = legs[p]; B16 = leg_frame(hip_t, base, T16a)
            mats = [leg_frame(hip_t, base, Dm(C7['torso'][i])) @ np.linalg.inv(B16) @ Dm(p16) for i in range(54)]
            out[p] = [[float(m[0, 2]), float(m[1, 2]), float(np.degrees(np.arctan2(m[1, 0], m[0, 0])))] for m in mats]
        else:
            out[p] = [list(map(float, C7[k][i])) for i in range(54)]
    return out
