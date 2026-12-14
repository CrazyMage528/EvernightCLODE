# Plate silhouettes (pose 16, world mm) from the final layers, as shapely polygons with holes
import numpy as np, cv2, json
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
LAY = '/home/claude/legmech/lay_v9/'
FILES = {'legL': '01_лист_нога_Л.png', 'legR': '02_лист_нога_П.png', 'braidL': '03_лист_коса_Л.png', 'braidR': '04_лист_коса_П.png',
         'dress': '05_p_платье_wb.png', 'lens': '06_линза.png', 'nakl': '07_накладка.png', 'collar': '08_g_воротник.png',
         'head': '09_g_голова.png', 'fistL': '10_g_рука_Л.png', 'fistR': '11_g_рука_П.png'}
def sil(name, thr=128, simp=0.08, minarea=0.5):
    a = cv2.imread(LAY + FILES[name], -1)[..., 3]
    m = (a >= thr).astype(np.uint8)
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys = []
    if hier is None: return Polygon()
    hier = hier[0]
    for i, c in enumerate(cs):
        if hier[i][3] != -1: continue
        ext = c[:, 0, :].astype(float)
        holes = []
        j = hier[i][2]
        while j != -1:
            holes.append(cs[j][:, 0, :].astype(float)); j = hier[j][0]
        w = lambda p: np.c_[xmin + (p[:, 0] + 0.5) / 25, ymax - (p[:, 1] + 0.5) / 25]
        if len(ext) < 4: continue
        P = Polygon(w(ext), [w(h) for h in holes if len(h) >= 4]).buffer(0)
        if P.area >= minarea: polys.append(P)
    return unary_union(polys).simplify(simp, preserve_topology=True)
if __name__ == '__main__':
    import pickle
    S = {k: sil(k) for k in FILES}
    for k, v in S.items(): print('%-7s area %7.1f mm² parts %d holes %d bounds %s' % (k, v.area, len(getattr(v, 'geoms', [v])), sum(len(g.interiors) for g in getattr(v, 'geoms', [v])), np.round(v.bounds, 1)))
    pickle.dump(S, open('sil.pkl', 'wb'))
