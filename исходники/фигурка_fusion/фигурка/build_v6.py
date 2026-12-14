# v6: magnetic front. Every moving part = white carrier (joints, universal) + art skin (sticker plate, on 2 magnets).
# Depth slots: parts that never touch share a slot. World: x right, y up, mm; pose 16 = canvas. Fusion: -Y toward the viewer.
import numpy as np, json, pickle, cv2, os, itertools
from shapely.geometry import Polygon, LineString, Point, box, MultiPoint
from shapely.ops import unary_union, nearest_points
from shapely import affinity
from motion import *
FLOOR = -64.0
os.environ['FLOOR'] = str(FLOOR + 2)
import legcheck as LC
OUT = '/home/claude/fig/out6'; os.makedirs(OUT + '/decals', exist_ok=True)
S = pickle.load(open('/home/claude/fig/sil.pkl', 'rb'))
X = json.load(open('/home/claude/legmech/legfit2_x.json'))
legs = {'legL': (np.array(X['legLg'][:2]), np.array(X['legLg'][2:4])), 'legR': (np.array(X['legR'][:2]), np.array(X['legR'][2:4]))}
Ms = motions(legs); poses = driver_poses(legs)
G4 = json.load(open('/home/claude/legmech/collar_geo4_2.5.json'))['torso_headN']; PIV, HP = np.array(G4['pivot']), np.array(G4['pin'])
tf = lambda g, m: affinity.affine_transform(g, [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[0, 2], m[1, 2]])
inv = np.linalg.inv

# ---- depth: slot s -> carrier [B-2.0, B], skin [B-3.6, B-2.0], B = -4.2 s
SLOT = {'braidL': 0, 'braidR': 0, 'legL': 1, 'legR': 1, 'lens': 1, 'nakl': 1, 'dress': 2, 'head': 3, 'collar': 4, 'fistL': 4, 'fistR': 4}
PITCH, TC, TS = 4.2, 2.0, 1.6
def Yc(p): B = -PITCH * SLOT[p]; return (B - TC, B)
def Ys(p): B = -PITCH * SLOT[p]; return (B - TC - TS, B - TC)
NS = max(SLOT.values()) + 1
Y_PANEL = (0.5, 3.0)
Y_SEAT = (-PITCH * (NS - 1) - TC - TS - 3.0, -PITCH * (NS - 1) - TC - TS - 0.5)

# ---- joints (world, pose 16)
R_BOSS, R_HOLE, R_SKINHOLE, R_SH, H_SH = 1.5, 1.45, 2.0, 2.5, 0.5     # boss d3, carrier hole d2.9 (ream to 3), skin clearance d4, shoulder d5 x 0.5
info = {}
for p in ('legL', 'legR'):
    plate, slot, hip16 = LC.leg_plate(p, *legs[p], Ms[p]); info[p] = (plate, slot, hip16)
pathC = np.array([(inv(Ms['collar'][i]) @ Ms['head'][i] @ np.r_[HP, 1])[:2] for i in range(54)])       # head pin path in the collar (pose-16 coords)
pathH = np.array([(inv(Ms['head'][i]) @ Ms['dress'][i] @ np.r_[PIV, 1])[:2] for i in range(54)])       # collar axle path seen from the head
FEAT = {  # joint features of each carrier: (kind, geometry in pose-16 world)
    'legL': [('hole', Point(info['legL'][2])), ('slot', LineString(info['legL'][1]))],
    'legR': [('hole', Point(info['legR'][2])), ('slot', LineString(info['legR'][1]))],
    'dress': [('boss', Point(info['legL'][2])), ('boss', Point(info['legR'][2])), ('boss', Point(PIV))],
    'collar': [('hole', Point(PIV)), ('slot', LineString(pathC))],
    'head': [('boss', Point(HP))]}
WALL = 3.0

# ---- where a carrier may be: inside its own art (0.5 mm in) or in a zone proven hidden in v5 (leg tongues, head extension)
ART = {p: S[p] for p in SLOT}
PLATE = dict(S); PLATE.update({p: info[p][0] for p in ('legL', 'legR')})
ALLOW = {p: PLATE[p].buffer(-0.5) for p in SLOT}

# ---- magnets d5 x 1: two per part, inside art (3.5 mm in), away from joints, and >= 7 mm (sideways, any frame)
# from magnets of other parts in the same or a neighbouring slot, so they do not tug at each other while moving.
MR, MT, MSEP = 2.0, 1.0, 6.5          # d4 x 1 magnets; braids fall back to d3 x 1 if they do not fit
MAG, CAR, MRP = {}, {}, {}
def forbidden(p):
    out = []
    for q, mq in MAG.items():
        if q == p or abs(SLOT[q] - SLOT[p]) > 1: continue
        for i in range(54):
            T = inv(Ms[p][i]) @ Ms[q][i]
            out += [Point((T @ np.r_[m, 1])[:2]) for m in mq]
    return unary_union([o.buffer(MSEP, 8) for o in out]) if out else None
def carrier_of(p, ma, mb, feats, fe, w=1.5, mr=MR):
    shapes = [Point(ma).buffer(mr + w), Point(mb).buffer(mr + w)]
    if feats:
        need = unary_union(shapes + [fe])
        c = need.convex_hull.intersection(ALLOW[p])
    else:
        need = LineString([ma, mb]).buffer(mr + w)
        c = need.intersection(ALLOW[p])
    if c.is_empty: return None
    for q in getattr(c, 'geoms', [c]):
        if q.geom_type == 'Polygon' and q.buffer(0.05).contains(need.intersection(ALLOW[p]).buffer(-0.05)) and q.buffer(0.05).contains(unary_union(shapes)):
            return q
    return None
def pick(p, mr=MR):
    feats = [(k, g) for k, g in FEAT.get(p, [])]
    fe = unary_union([g.buffer(R_BOSS + WALL) if k != 'slot' else g.buffer(R_HOLE + WALL) for k, g in feats]) if feats else None
    R = ART[p].buffer(-(mr + 1.0)).intersection(ALLOW[p].buffer(-(mr + 0.5)))
    if feats: R = R.difference(unary_union([g.buffer(R_BOSS + mr + 1.5) for _, g in feats]))
    F = forbidden(p)
    if F is not None: R = R.difference(F)
    x0, y0, x1, y1 = R.bounds; st = 1.25
    pts = np.array([(x, y) for x in np.arange(x0, x1, st) for y in np.arange(y0, y1, st) if R.contains(Point(x, y))])
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    cen = np.array(R.centroid.coords[0])
    DT = min(18.0, 0.8 * D.max())
    rng = np.random.default_rng(1)
    tries = [(dt_, w) for w in (1.5, 1.0) for dt_ in (DT, DT * 0.8, DT * 0.64, DT * 0.51, 8.0, 6.0) if dt_ >= 2 * mr + 2]
    for DT, w in tries:
        ii, jj = np.where((D > 0.85 * DT) & (D < 1.15 * DT)); keep = ii < jj; ii, jj = ii[keep], jj[keep]
        if len(ii) > 2500: sel = rng.choice(len(ii), 2500, replace=False); ii, jj = ii[sel], jj[sel]
        best = None
        for a, b in zip(ii, jj):
            c = carrier_of(p, pts[a], pts[b], feats, fe, w, mr)
            if c is None: continue
            sc = c.area if feats else np.linalg.norm((pts[a] + pts[b]) / 2 - cen) * 30 + c.area * 0.2
            if best is None or sc < best[0]: best = (sc, pts[a], pts[b], c)
        if best: return [best[1].tolist(), best[2].tolist()], best[3], (DT, w)
    raise RuntimeError('no magnet pair for ' + p)
for p in ('dress', 'head', 'collar', 'braidL', 'braidR', 'legL', 'legR', 'lens', 'nakl', 'fistL', 'fistR'):
    try:
        MAG[p], c, dt = pick(p); MRP[p] = MR
    except RuntimeError:
        MAG[p], c, dt = pick(p, 1.5); MRP[p] = 1.5; print('  d3 magnets for', p)
    if dt[1] != 1.5: print('  thin carrier wall for', p, dt)
    CAR[p] = c.buffer(0.8, join_style=1).buffer(-0.8, join_style=1).intersection(ALLOW[p])
    if CAR[p].geom_type != 'Polygon': CAR[p] = max(CAR[p].geoms, key=lambda q: q.area)
    print('  magnets %-7s d%.0f spacing %.1f mm' % (p, 2 * MRP[p], np.linalg.norm(np.subtract(*MAG[p]))))

# holes and slots cut through carriers; skin clearance holes
cutC = {p: [] for p in SLOT}; cutS = {p: [] for p in SLOT}
for p in ('legL', 'legR'):
    cutC[p] += [Point(info[p][2]).buffer(R_HOLE, 32), LineString(info[p][1]).buffer(R_HOLE, 16)]
    cutS[p] += [Point(info[p][2]).buffer(R_SKINHOLE, 32), LineString(info[p][1]).buffer(R_SKINHOLE, 16)]       # hip boss and base boss tip pass the leg skin
cutC['collar'] += [Point(PIV).buffer(R_HOLE, 32), LineString(pathC).buffer(R_HOLE, 16)]
cutS['dress'] += [Point(PIV).buffer(1.7, 32)]                                   # axle fixed to the dress: tight clearance
cutS['head'] += [Point(HP).buffer(1.7, 32), LineString(pathH).buffer(3.0, 16)]   # own pin; collar axle path (as in v5, 3 mm from axle centre)
cutC['head'] += [LineString(pathH).buffer(3.0, 16)]
SKIN = {p: (ART[p].difference(unary_union(cutS[p])) if cutS[p] else ART[p]) for p in SLOT}
CARF = {p: (CAR[p].difference(unary_union(cutC[p])) if cutC[p] else CAR[p]) for p in SLOT}

# ---- static: panel with pads under the base bosses, seat front, floor, sides
seat = lambda x: -8.022 + 0.035 * x
panel = box(-42 + 12, FLOOR + 2, 42 - 12, 0).buffer(12, 16).intersection(box(-42, FLOOR + 2, 42, 0))
front = Polygon([(-62, FLOOR + 2), (62, FLOOR + 2), (62, seat(62)), (-62, seat(-62))])
front = front.buffer(-6, join_style=1).buffer(6, join_style=1).union(box(-62, FLOOR + 2, 62, FLOOR + 10))
PAD_R = 5.0
pads = [Point(legs[p][1]).buffer(PAD_R, 32) for p in ('legL', 'legR')]
Y_PAD = (Yc('legL')[1] + 0.2, Y_PANEL[0])

# ---- export
def p16(p): return LB[PART[p][1]]['driver_pose_at_frame']
def to_local(g, p):
    if p not in PART: return g
    Li = inv(Dm(p16(p))); return affinity.affine_transform(g, [Li[0, 0], Li[0, 1], Li[1, 0], Li[1, 1], Li[0, 2], Li[1, 2]])
def lpt(pt, p):
    if p not in PART: return np.asarray(pt, float)
    return (inv(Dm(p16(p))) @ np.r_[pt, 1])[:2]
def polys_of(g):
    out = []
    for q in getattr(g, 'geoms', [g]):
        if q.is_empty or q.area < 0.3: continue
        q = q.simplify(0.05, preserve_topology=True)
        out.append({'ext': np.round(np.array(q.exterior.coords)[:-1], 3).tolist(), 'holes': [np.round(np.array(h.coords)[:-1], 3).tolist() for h in q.interiors if Polygon(h).area > 0.2]})
    return out
KIND = {'legL': 'leg', 'legR': 'leg', 'braidL': 'hair', 'braidR': 'hair', 'dress': 'dress', 'lens': 'white', 'nakl': 'dark', 'head': 'hair', 'collar': 'white', 'fistL': 'dark', 'fistR': 'dark'}
comps, pockets, bosses, magnets = {}, [], [], []
POLE = {p: ('S' if p in ('braidR', 'legR', 'nakl', 'fistR') else 'N') for p in SLOT}
for p in SLOT:
    s = SLOT[p]
    comps['%d %s каркас' % (s, p)] = {'part': p, 'role': 'carrier', 'kind': 'frame', 'Y': list(Yc(p)), 'polys': polys_of(to_local(CARF[p], p))}
    # skin = two bodies printed as one plate: a full front sheet (decal face, Fusion loses decals on faces of a body with pockets)
    # and a back sheet with the magnet holes
    mh = unary_union([Point(m).buffer(MRP[p] + 0.05, 32) for m in MAG[p]])
    yb = Ys(p)[1] - MT - 0.05
    comps['%d %s рисунок' % (s, p)] = {'part': p, 'role': 'skin', 'kind': KIND[p], 'Y': list(Ys(p)),
                                      'bodies': [{'Y': [Ys(p)[0], yb], 'polys': polys_of(to_local(SKIN[p], p))},
                                                 {'Y': [yb, Ys(p)[1]], 'polys': polys_of(to_local(SKIN[p].difference(mh), p))}]}
    for m in MAG[p]:
        c = Point(m).buffer(MRP[p] + 0.05, 32)
        pockets.append({'comp': '%d %s каркас' % (s, p), 'Y': [Yc(p)[0], Yc(p)[0] + MT + 0.05], 'polys': polys_of(to_local(c, p))})
        lp = np.round(lpt(m, p), 3).tolist()
        # polarity key: in a pair of look-alike parts (braids, legs, arms, fists) the right one has its magnets flipped,
        # so a left plate pushes away from the right carrier. pole = which pole faces the joint between carrier and plate
        pc = POLE[p]; ps = 'S' if pc == 'N' else 'N'
        magnets.append({'comp': '%d %s каркас' % (s, p), 'pt': lp, 'r': MRP[p], 'Y': [Yc(p)[0], Yc(p)[0] + MT], 'pole': pc})
        magnets.append({'comp': '%d %s рисунок' % (s, p), 'Y': [Ys(p)[1] - MT, Ys(p)[1]], 'pt': lp, 'r': MRP[p], 'pole': ps})
comps['-1 панель'] = {'part': None, 'role': 'static', 'kind': 'wall', 'Y': list(Y_PANEL), 'polys': polys_of(panel)}
comps['-1 панель площадки'] = {'part': None, 'role': 'static', 'kind': 'wall', 'Y': list(Y_PAD), 'polys': polys_of(unary_union(pads))}
comps['%d стенка сиденья' % NS] = {'part': None, 'role': 'static', 'kind': 'box', 'Y': list(Y_SEAT), 'polys': polys_of(front)}
# collar axle: counterbore on the collar carrier front for the melted head
pockets.append({'comp': '4 collar каркас', 'Y': [Yc('collar')[0], Yc('collar')[0] + 0.8], 'polys': polys_of(to_local(Point(PIV).buffer(3.0, 32), 'collar'))})
def boss(name, own_comp, own_part, pt16, Y0, Y1, sh=None):
    d = {'name': name, 'comp': own_comp, 'pt': np.round(lpt(pt16, own_part), 3).tolist(), 'r': R_BOSS, 'Y': [round(Y0, 3), round(Y1, 3)]}
    if sh: d['shoulder'] = {'r': R_SH, 'Y': [round(sh[0], 3), round(sh[1], 3)]}
    bosses.append(d)
cd, cl, ch, cc = '2 dress каркас', '1 %s каркас', '3 head каркас', '4 collar каркас'
yd = Yc('dress')
for p, nm in (('legL', 'бедро Л'), ('legR', 'бедро П')):
    boss(nm, cd, 'dress', info[p][2], yd[1], Yc(p)[1] + 0.6, sh=(yd[1], yd[1] + H_SH))                 # dress carrier back -> through leg skin and carrier (+0.6 to melt)
for p, nm in (('legL', 'основание Л'), ('legR', 'основание П')):
    boss(nm, '-1 панель площадки', None, legs[p][1], Y_PAD[0], Yc(p)[0] - 0.6)                        # pad front -> through leg carrier slot (+0.6 to melt)
boss('ось воротника', cd, 'dress', PIV, yd[0], Yc('collar')[0], sh=(Yc('collar')[1] + H_SH + 0.05, Yc('collar')[1] + 0.05))
boss('палец воротника', ch, 'head', HP, Yc('head')[0], Yc('collar')[0], sh=(Yc('collar')[1] + H_SH + 0.05, Yc('collar')[1] + 0.05))
# fix: the collar axle passes the dress skin, the head carrier and skin; the shoulder sits in the gap in front of the head skin
pose = {p: [[round(v, 4) for v in q] for q in poses[p]] for p in SLOT}
blocks = [{'name': 'дно', 'x': [-62, 62], 'y': [FLOOR, FLOOR + 2], 'Y': [Y_SEAT[0], Y_PANEL[1]]},
          {'name': 'боковина Л', 'x': [-62, -60], 'y': [FLOOR + 2, seat(-62) - 1], 'Y': [Y_SEAT[1], Y_PANEL[1]]},
          {'name': 'боковина П', 'x': [60, 62], 'y': [FLOOR + 2, seat(62) - 1], 'Y': [Y_SEAT[1], Y_PANEL[1]]}]
# decals on skins (same art and anchoring as v5)
B = json.load(open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json')); xmin, ymax = B['xmin'], B['ymax']
decals = {}
# Fusion sometimes does not draw a decal (found by trial): the left braid draws when centred on the face's pointOnFace,
# the head only with chained faces. Local coords.
ANCHOR_LOCAL = {'braidL': (2.511, 9.809), 'head': (7.597, 17.872)}
for p in SLOT:
    im = cv2.imread('/home/claude/legmech/lay_v9/' + __import__('sil').FILES[p], -1)
    a = im[..., 3]; ys, xs = np.where(a > 0); x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    Sp = SKIN[p].buffer(-1.0)
    if Sp.geom_type != 'Polygon': Sp = max(Sp.geoms, key=lambda q: q.area)
    bc = Point(xmin + (x0 + x1) / 50, ymax - (y0 + y1) / 50)
    anc = bc if Sp.contains(bc) else nearest_points(Sp, bc)[0]
    if p in ANCHOR_LOCAL: anc = Point((Dm(p16(p)) @ np.r_[ANCHOR_LOCAL[p], 1])[:2])
    ax_, ay_ = (anc.x - xmin) * 25, (ymax - anc.y) * 25
    hx = int(np.ceil(max(ax_ - x0, x1 - ax_))); hy = int(np.ceil(max(ay_ - y0, y1 - ay_)))
    cx0, cy0 = int(round(ax_)) - hx, int(round(ay_)) - hy
    pad = np.zeros((2 * hy, 2 * hx, 4), np.uint8)
    sx0, sy0 = max(cx0, 0), max(cy0, 0); sx1, sy1 = min(cx0 + 2 * hx, im.shape[1]), min(cy0 + 2 * hy, im.shape[0])
    pad[sy0 - cy0:sy1 - cy0, sx0 - cx0:sx1 - cx0] = im[sy0:sy1, sx0:sx1]
    small = cv2.resize(pad, (max(8, 2 * hx * 10 // 25), max(8, 2 * hy * 10 // 25)), interpolation=cv2.INTER_AREA)
    fn = 'decal_%s.png' % p; cv2.imwrite(OUT + '/decals/' + fn, small)
    c = lpt((xmin + cx0 / 25 + hx / 25, ymax - cy0 / 25 - hy / 25), p)
    decals['%d %s рисунок' % (SLOT[p], p)] = {'file': fn, 'center': np.round(c, 3).tolist(), 'w': round(2 * hx / 25, 3), 'h': round(2 * hy / 25, 3),
                                              'angle': round(-p16(p)[2], 4), 'px': [small.shape[1], small.shape[0]], 'chain': p == 'head', 'face_Y': Ys(p)[0]}
D = {'decal_scale': [0.1, 0.1], 'N': 54, 'comps': comps, 'pose': pose, 'bosses': bosses, 'magnets': magnets, 'magnet': {'r': MR, 't': MT},
     'pockets': pockets, 'blocks': blocks, 'decals': decals}
json.dump(D, open(OUT + '/fig6.json', 'w'), ensure_ascii=False)
pickle.dump({'CAR': CAR, 'CARF': CARF, 'SKIN': SKIN, 'MAG': MAG, 'MRP': MRP, 'pads': pads, 'info': info, 'pathC': pathC, 'pathH': pathH, 'SLOT': SLOT,
             'Yc': {p: Yc(p) for p in SLOT}, 'Ys': {p: Ys(p) for p in SLOT}, 'Y_PAD': Y_PAD, 'Y_SEAT': Y_SEAT}, open(OUT + '/geo6.pkl', 'wb'))
print('depth: panel back %.1f .. seat front %.1f = %.1f mm' % (Y_PANEL[1], Y_SEAT[0], Y_PANEL[1] - Y_SEAT[0]))
for p in SLOT:
    print('%-7s slot %d carrier %6.0f mm2 (%s) skin %6.0f  magnets %s' % (p, SLOT[p], CARF[p].area, CARF[p].geom_type, SKIN[p].area, np.round(MAG[p], 1).tolist()))
print('bosses', [(b['name'], b['Y']) for b in bosses])
print('json %.0f kB' % (os.path.getsize(OUT + '/fig6.json') / 1024))
