import numpy as np
from shapely.geometry import Polygon, Point
from shapely import affinity
def inv_(a): return np.tan(a) - a
def involute_gear(z, m=1.0, pa=20.0, bl=0.08, shift=0.0, n=8):
    """spur gear outline centred at 0, a tooth on +x. bl = backlash per flank (mm at pitch), shift = profile shift x (in m)"""
    pa = np.radians(pa); rp = z * m / 2; rb = rp * np.cos(pa); ra = rp + m * (1 + shift); rf = rp - m * (1.25 - shift)
    half_p = np.pi / (2 * z) + 2 * shift * m * np.tan(pa) / (2 * rp) - bl / rp     # half tooth angle at pitch circle
    rs = np.linspace(max(rb, rf), ra, n)
    flank = [(r, half_p + inv_(pa) - inv_(np.arccos(min(1, rb / r)))) for r in rs]
    if rf < rb: flank = [(rf, flank[0][1])] + flank
    pts = []
    for k in range(z):
        a0 = 2 * np.pi * k / z
        side = [(r * np.cos(a0 - t), r * np.sin(a0 - t)) for r, t in flank]
        other = [(r * np.cos(a0 + t), r * np.sin(a0 + t)) for r, t in flank[::-1]]
        pts += side + other
    return Polygon(pts).buffer(0)
if __name__ == '__main__':
    import json
    d = json.load(open('/home/claude/drive/out7/fig7.json'))
    pg = d['pose']['gear']
    for shift, cd in ((0.0, 25.0), (0.3, 25.3), (0.4, 25.4), (0.5, 25.5)):
        G = involute_gear(40); Pn = involute_gear(10, shift=shift)
        best = None
        for ph in np.arange(0, 36, 1.0):
            worst = 0; minsep = 9
            for i in range(0, 54):
                gg = affinity.rotate(G, pg[i][2], origin=(0, 0)); pn = affinity.translate(affinity.rotate(Pn, -4 * pg[i][2] + ph, origin=(0, 0)), 0, -cd)
                worst = max(worst, gg.intersection(pn).area)
            if best is None or worst < best[1]: best = (ph, worst)
        print('shift', shift, 'cd', cd, 'best phase', best)
