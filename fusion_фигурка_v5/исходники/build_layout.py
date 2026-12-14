# Figure layout for Fusion (format of tools/v3_fusion.json + pockets + decals). World: x right, y up, mm; pose 16 = canvas.
import numpy as np, json, pickle, cv2, os
from shapely.geometry import Polygon, MultiPolygon, LineString, Point, box
from shapely.ops import unary_union
from shapely import affinity
from motion import *
os.environ['FLOOR'] = '-62'
import legcheck as LC
OUT = '/home/claude/fig/out'; os.makedirs(OUT + '/decals', exist_ok=True)
PITCH, T = 3.0, 2.5
FLOOR = -64.0                                                   # box bottom (floor plate -64..-62)
X = json.load(open('/home/claude/legmech/legfit2_x.json'))
legs = {'legL': (np.array(X['legLg'][:2]), np.array(X['legLg'][2:4])), 'legR': (np.array(X['legR'][:2]), np.array(X['legR'][2:4]))}
os.environ['FLOOR'] = str(FLOOR + 2)
res, plates, info = LC.check(legs, verbose=False)
Ms = motions(legs); poses = driver_poses(legs)
G4 = json.load(open('/home/claude/legmech/collar_geo4_2.5.json'))['torso_headN']; PIV, HP = np.array(G4['pivot']), np.array(G4['pin'])
HOLE_R, SLOT_HW = 1.1, 1.15
def p16(p): return LB[PART[p][1]]['driver_pose_at_frame']
def to_local(g, p): Li = np.linalg.inv(Dm(p16(p))); return affinity.affine_transform(g, [Li[0, 0], Li[0, 1], Li[1, 0], Li[1, 1], Li[0, 2], Li[1, 2]])
def lpt(pt, p): Li = np.linalg.inv(Dm(p16(p))); return (Li @ np.r_[pt, 1])[:2]
cut = {p: [] for p in Z}; pockets = []
# leg holes (hip) and slots (base pin path in the leg plate)
for p in ('legL', 'legR'):
    slot, hip16 = info[p]
    cut[p] += [Point(hip16).buffer(HOLE_R, 24), LineString(slot).buffer(SLOT_HW, 16)]
BL = 1.7                                                         # blind hole depth (plate 2.5)
pockets += [{'part': 'dress', 'face': 'back', 'depth': BL, 'poly': Point(info['legL'][1]).buffer(HOLE_R, 24)},
            {'part': 'dress', 'face': 'back', 'depth': BL, 'poly': Point(info['legR'][1]).buffer(HOLE_R, 24)},
            {'part': 'dress', 'face': 'front', 'depth': BL, 'poly': Point(PIV).buffer(HOLE_R, 24)},
            {'part': 'collar', 'face': 'back', 'depth': BL, 'poly': Point(PIV).buffer(HOLE_R, 24)},
            {'part': 'head', 'face': 'front', 'depth': BL, 'poly': Point(HP).buffer(HOLE_R, 24)},
            {'part': 'panel', 'face': 'front', 'depth': BL, 'poly': Point(legs['legL'][1]).buffer(HOLE_R, 24)},
            {'part': 'panel', 'face': 'front', 'depth': BL, 'poly': Point(legs['legR'][1]).buffer(HOLE_R, 24)}]
# blind slot on the back of the collar for the head pin: the pin's path in the collar plate
pathC = np.array([(np.linalg.inv(Ms['collar'][i]) @ Ms['head'][i] @ np.r_[HP, 1])[:2] for i in range(54)])
pockets.append({'part': 'collar', 'face': 'back', 'depth': 1.7, 'poly': LineString(pathC).buffer(SLOT_HW, 16)})
parts = {}
def polys_of(g):
    out = []
    for q in getattr(g, 'geoms', [g]):
        if q.is_empty or q.area < 0.3: continue
        out.append({'ext': np.round(np.array(q.exterior.coords)[:-1], 3).tolist(), 'holes': [np.round(np.array(h.coords)[:-1], 3).tolist() for h in q.interiors if Polygon(h).area > 0.2]})
    return out
KIND = {'legL': 'leg', 'legR': 'leg', 'braidL': 'hair', 'braidR': 'hair', 'dress': 'dress', 'lens': 'white', 'nakl': 'dark', 'head': 'hair', 'collar': 'white', 'fistL': 'dark', 'fistR': 'dark'}
for p, z in Z.items():
    g = plates[p].difference(unary_union(cut[p])) if cut[p] else plates[p]
    g = g.simplify(0.05, preserve_topology=True)
    parts[p] = {'z': z, 'kind': KIND[p], 'polys': polys_of(to_local(g, p)), 'driver': PART[p][0]}
# static: back panel (layer -1), box front wall (in front of the figure), floor, sides
seat = lambda x: -8.022 + 0.035 * x
panel = box(-42 + 12, FLOOR + 2, 42 - 12, 0).buffer(12, 16).intersection(box(-42, FLOOR + 2, 42, 0))
front = Polygon([(-62, FLOOR + 2), (62, FLOOR + 2), (62, seat(62)), (-62, seat(-62))])
front = front.buffer(-6, join_style=1).buffer(6, join_style=1).union(box(-62, FLOOR + 2, 62, FLOOR + 10))     # rounded top corners
ZF = max(Z.values()) + 1
parts['panel'] = {'z': -1, 'kind': 'wall', 'polys': polys_of(panel), 'driver': None}
parts['seatfront'] = {'z': ZF, 'kind': 'box', 'polys': polys_of(front), 'driver': None}
Yz = lambda z: (-z * PITCH - T, -z * PITCH)                    # Fusion Y range of layer z (-Y toward the viewer)
blocks = [{'name': 'floor', 'x': [-62, 62], 'y': [FLOOR, FLOOR + 2], 'Y': [Yz(ZF)[0], Yz(-1)[1]]},
          {'name': 'side L', 'x': [-62, -60], 'y': [FLOOR + 2, seat(-62) - 1], 'Y': [Yz(ZF)[1], Yz(-1)[1]]},
          {'name': 'side R', 'x': [60, 62], 'y': [FLOOR + 2, seat(62) - 1], 'Y': [Yz(ZF)[1], Yz(-1)[1]]}]
# pins: owner part, the two layers they join, pose-16 point
def pin(name, own, pt16, Y0, Y1, r=1.0):
    ptl = lpt(pt16, own) if own in PART else np.asarray(pt16)
    return {'name': name, 'own': own, 'pt': np.round(ptl, 3).tolist(), 'r': r, 'Y': [round(Y0, 3), round(Y1, 3)]}
zf = lambda p: Yz(Z[p])                                           # (front, back) Y of a layer
pins = [pin('бедро Л', 'dress', info['legL'][1], zf('legL')[1], zf('dress')[1] - BL + 0.0),
        pin('бедро П', 'dress', info['legR'][1], zf('legR')[1], zf('dress')[1] - BL + 0.0),
        pin('основание Л', 'panel', legs['legL'][1], zf('legL')[0] - 0.0, Yz(-1)[0] + BL),
        pin('основание П', 'panel', legs['legR'][1], zf('legR')[0] - 0.0, Yz(-1)[0] + BL),
        pin('ось воротника', 'dress', PIV, zf('collar')[1] - BL, zf('dress')[0] + BL),
        pin('палец воротника', 'head', HP, zf('collar')[1] - 1.5, zf('head')[0] + BL)]
pose = {p: [[round(v, 4) for v in q] for q in poses[p]] for p in Z}
for p in ('panel', 'seatfront'): pose[p] = [[0, 0, 0]] * 54
pk = [{'part': q['part'], 'face': q['face'], 'depth': q['depth'], 'polys': polys_of(to_local(q['poly'], q['part']) if q['part'] in PART else q['poly'])} for q in pockets]
# decal images: each layer's art cropped to its pose-16 bbox, 10 px/mm; placement given in the part's local frame
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
decals = {}
for p in Z:
    im = cv2.imread('/home/claude/legmech/lay_v9/' + __import__('sil').FILES[p], -1)
    a = im[..., 3]; ys, xs = np.where(a > 0); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    # Fusion centres a decal on a point that must lie on the face: anchor = point of the plate (inset 1 mm) nearest the art bbox centre
    poly16 = S_plate = plates[p].buffer(-1.0)
    bc = Point(xmin + (x0 + x1) / 50, ymax - (y0 + y1) / 50)
    anc = bc if S_plate.contains(bc) else __import__('shapely.ops', fromlist=['nearest_points']).nearest_points(S_plate, bc)[0]
    ax_, ay_ = (anc.x - xmin) * 25, (ymax - anc.y) * 25                     # anchor in canvas px
    hx = int(np.ceil(max(ax_ - x0, x1 - ax_))); hy = int(np.ceil(max(ay_ - y0, y1 - ay_)))
    cx0, cy0 = int(round(ax_)) - hx, int(round(ay_)) - hy
    pad = np.zeros((2 * hy, 2 * hx, 4), np.uint8)
    sx0, sy0 = max(cx0, 0), max(cy0, 0); sx1, sy1 = min(cx0 + 2 * hx, im.shape[1]), min(cy0 + 2 * hy, im.shape[0])
    pad[sy0 - cy0:sy1 - cy0, sx0 - cx0:sx1 - cx0] = im[sy0:sy1, sx0:sx1]
    small = cv2.resize(pad, (max(8, 2 * hx * 10 // 25), max(8, 2 * hy * 10 // 25)), interpolation=cv2.INTER_AREA)
    fn = 'decal_%s.png' % p; cv2.imwrite(OUT + '/decals/' + fn, small)
    wx0 = xmin + cx0 / 25; wy1 = ymax - cy0 / 25
    c = lpt((wx0 + hx / 25, wy1 - hy / 25), p); ang = -p16(p)[2]
    decals[p] = {'file': fn, 'center': np.round(c, 3).tolist(), 'w': round(2 * hx / 25, 3), 'h': round(2 * hy / 25, 3), 'angle': round(ang, 4), 'px': [small.shape[1], small.shape[0]],
                 'moved_mm': round(bc.distance(anc), 2)}
D = {'decal_scale': [0.1, 0.1], 'N': 54, 'PITCH': PITCH, 'T': T, 'parts': parts, 'pose': pose, 'pins': pins, 'pockets': pk, 'blocks': blocks, 'decals': decals,
     'checks': {k: (v if not isinstance(v, tuple) else list(v)) for k, v in res.items()}}
json.dump(D, open(OUT + '/fig_fusion.json', 'w'), ensure_ascii=False)
print('parts', {k: (v['z'], len(v['polys']), sum(len(q['holes']) for q in v['polys'])) for k, v in parts.items()})
print('pins', [(q['name'], q['own'], q['Y']) for q in pins]); print('pockets', [(q['part'], q['face']) for q in pk]); print('pockets', len(pk), 'slot path length %.1f mm' % np.ptp(pathC, 0).max())
print({k: (v['moved_mm'], v['px']) for k, v in decals.items()}); print('json size %.0f kB' % (os.path.getsize(OUT + '/fig_fusion.json') / 1024)); print(res)
