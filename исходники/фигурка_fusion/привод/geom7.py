# v7 final geometry: every plate in its local frame, its depth (Fusion Y), pins, magnets, decals -> fig7.json for Fusion.
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
from motion import LB, PART, C7
from shapely import contains_xy
from scipy.sparse.csgraph import minimum_spanning_tree
RT = pickle.load(open('/home/claude/drive/route7.pkl', 'rb'))['R']
CL = pickle.load(open('/home/claude/drive/classify7.pkl', 'rb'))
Z = pickle.load(open('/home/claude/drive/levels7.pkl', 'rb'))
LD = pickle.load(open('/home/claude/drive/layout7_data.pkl', 'rb'))
D6 = json.load(open('/home/claude/fig/out6/fig6.json'))
inv = np.linalg.inv
OUT = '/home/claude/drive/out7'; os.makedirs(OUT, exist_ok=True)
BODY_OF = {'dress': 'torso', 'head': 'head', 'lens': 'armL', 'nakl': 'armR', 'fistL': 'fistL', 'fistR': 'fistR', 'braidL': 'braidL', 'braidR': 'braidR'}
PART_OF = {v: k for k, v in BODY_OF.items()}
def P5m(b, i): P = POSE5[b][i]; return Dm(P)
def p16(p): return LB[PART[p][1]]['driver_pose_at_frame']
def mat_aff(g, m): return affinity.affine_transform(g, [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[0, 2], m[1, 2]])
# ---- local frames for export: figure parts use the v6 local frame (pose = their driver), drive bodies their v5 frame
def to_local_part(gw16, p): return mat_aff(gw16, inv(Dm(p16(p))))
def b2local(g, b):
    """v5 body-frame geometry -> export local frame"""
    if b in PART_OF:
        p = PART_OF[b]
        # world at frame 16 of this body, then the v6 part's motion maps world16(pose16 layout) -> frame: world_i = MM[p][i] @ world16
        # so world16 = inv(MM[p][16]) @ world_16frame
        w = mat_aff(g, P5m(b, 16)); w16 = mat_aff(w, inv(MM[p][16]))
        return to_local_part(w16, p)
    return g
def b2localpt(pt, b): return np.array(b2local(Point(*pt), b).coords[0])
DP = {p: D6['pose'][p] for p in D6['pose']}
for b, p in PART_OF.items():
    q = np.array([3.0, 7.0]); ql = b2localpt(q, b)
    err = max(np.linalg.norm(Dm(np.array(DP[p][i]))[:2, :2] @ ql + Dm(np.array(DP[p][i]))[:2, 2] - (P5m(b, i)[:2, :2] @ q + P5m(b, i)[:2, 2])) for i in range(N))
    assert err < 0.01, (b, err)
print('frames consistent (v5 bodies vs v6 parts)')
# ---------------- depth ----------------
ART = list(G6['SLOT'])
MECH = ['torsoB', 'armLB', 'fistLB', 'fistRB', 'bar', 'barF', 'car', 'rod', 'gear', 'crank2', 'crank3', 'cam']
LV = sorted(set(Z.values()))
TA, TM, GAP = 3.6, 2.5, 0.5
YB = {}; y = 0.0
for L in LV:
    T = TA if any(Z[p] == L for p in ART) else TM
    YB[L] = y; y = y - T - GAP
Y_FRONT15 = YB[max(LV)] - TA
def Yc(p): b = YB[Z[p]]; return (b - 2.0, b)                  # carrier of an art part
def Ys(p): b = YB[Z[p]]; return (b - TA, b - 2.0)             # skin
def Ym(k): b = YB[Z[k]]; return (b - TM, b)                   # drive plate
Y_REAR = (0.5, 3.0)
Y_SEAT = (Y_FRONT15 - 0.5 - 2.5, Y_FRONT15 - 0.5)
print('depth: rear wall back %.1f .. seat front %.1f = %.1f mm' % (Y_REAR[1], Y_SEAT[0], Y_REAR[1] - Y_SEAT[0]))
def Yof(k):
    if k in ART: return (Ys(k)[0], Yc(k)[1])
    if k == 'rear': return Y_REAR
    if k == 'panel': return Ym('panel') if 'panel' in Z else None
    return Ym(k)
# ---------------- pins (every joint) ----------------
CARRY = {'torsoB': 'dress', 'armLB': 'lens', 'fistLB': 'fistL', 'fistRB': 'fistR', 'barF': 'bar'}
def frame_of(k):
    """(pose key, v5 body or None) of plate k"""
    if k in ART: return k, BODY_OF.get(k)
    if k in CARRY: return CARRY[k], V5.PARTS[k].body
    if k in ('gear', 'crank2', 'crank3', 'cam'): return 'gear', 'gear'
    if k in ('bar', 'car', 'rod'): return k, k
    return None, None
def world_to_local(k, pw, i):
    key, b = frame_of(k)
    if key is None: return np.asarray(pw)
    if key in ART: return (inv(Dm(np.array(DP[key][i]))) @ np.r_[pw, 1])[:2]
    return (inv(P5m(b, i)) @ np.r_[pw, 1])[:2]
JOINTS = {jj['name']: jj for jj in LD['J']}
PINS = []
def face_toward(k, other):
    y0, y1 = Yof(k); o0, o1 = Yof(other)
    return y0 if o1 <= y0 else y1                                    # front face if the other plate is in front (more negative Y)
def far_face(k, other):
    y0, y1 = Yof(k); o0, o1 = Yof(other)
    if k in ART:                                                     # art target: the pin lives in the carrier
        c0, c1 = Yc(k)
        return c1 if o1 <= y0 else c0
    return y1 if o1 <= y0 else y0
def add_pin(name, owner, target, path, r, through=()):
    pl = world_to_local(owner, path[16], 16)
    ya = face_toward(owner, target)
    if owner in ART:
        c0, c1 = Yc(owner); ya = c1 if Yof(target)[0] >= c1 else c0
    yb = far_face(target, owner)
    PINS.append(dict(name=name, owner=owner, target=target, pt=np.round(pl, 3).tolist(), r=r, Y=sorted([round(ya, 3), round(yb, 3)]), through=list(through), path=path))
R_DRV, R_V6 = 1.0, 1.5
V6J = {'hipL', 'hipR', 'baseL', 'baseR', 'collar axle', 'collar pin'}
for jn, jj in JOINTS.items():
    if jn.startswith('shaft') or jn in ('elbowL', 'elbowLB', 'elbowR', 'elbowRB'): continue
    r = 1.5 if (jn in V6J or jn.startswith('post')) else R_DRV
    a, b = jj['a'], jj['b']
    if a == 'rear' or a == 'panel': add_pin(jn, a, b, jj['path'], r)
    else: add_pin(jn, a, b, jj['path'], r)
# elbow axles: one D-pin from the fist back through the lever (keyed) and the arm (bearing)
for s_, arm in (('L', 'lens'), ('R', 'nakl')):
    pth = JOINTS['elbow' + s_]['path']; lev = 'fist%sB' % s_
    ends = sorted([Yof(arm)[0], Yof(arm)[1], Yof(lev)[0], Yof(lev)[1]])
    pl = world_to_local('fist' + s_, pth[16], 16)
    c0, c1 = Yc('fist' + s_)
    yb = max(Yc(arm)[1] if arm in ART else Yof(arm)[1], Yof(lev)[1])
    PINS.append(dict(name='локоть ' + s_, owner='fist' + s_, target=arm, pt=np.round(pl, 3).tolist(), r=1.0, Y=[round(c1, 3), round(yb, 3)], through=[lev], path=pth))
# main shaft d3 from the rear wall to the front-most shaft plate
front_shaft = min(('gear', 'crank2', 'crank3', 'cam'), key=lambda k: Ym(k)[0])
PINS.append(dict(name='вал', owner='rear', target=front_shaft, pt=V5.W('gear', [0, 0])[0].tolist(), r=1.5, Y=[round(Ym(front_shaft)[0], 3), Y_REAR[0]], through=['gear', 'crank2', 'crank3', 'cam', 'bar', 'rod'], path=V5.W('gear', [0, 0])))
print('pins:', len(PINS))
for q in PINS: print('  %-14s %-7s -> %-7s r %.1f  length %.1f mm' % (q['name'], q['owner'], q['target'], q['r'], q['Y'][1] - q['Y'][0]))
# lens post moved off the lens magnet (v6 lens frame; clear of all foreign pins by >= 8 mm)
POST_LENS_OLD = None
for q in PINS:
    if q['name'] == 'post lens':
        POST_LENS_OLD = np.array(q['pt']); q['pt'] = [31.366, -10.037]
        q['path'] = np.array([(Dm(np.array(DP['lens'][i])) @ np.r_[q['pt'], 1])[:2] for i in range(N)])
pickle.dump(dict(PINS=PINS, YB=YB, Z=Z), open(OUT + '/pins7.pkl', 'wb'))
# ---------------- plate shapes (world16 for art parts, v5 body frame for drive plates) ----------------
def bodyshape_w16(k):                      # routed drive/extension shape of v5 body plate k -> world16 (pose-16 layout) of its part
    b = RT[k]['body']; p = PART_OF[b]
    return mat_aff(mat_aff(RT[k]['shape'], P5m(b, 16)), inv(MM[p][16]))
seatz = Polygon([(-80, -80), (80, -80), (80, SEAT(80)), (-80, SEAT(-80))])
PANELG = Polygon([(-42, SEAT(-42) - 1.5), (42, SEAT(42) - 1.5), (42, 0), (-42, 0)]).union(unary_union([Point(LEGS[l][1]).buffer(5.0) for l in ('legL', 'legR')]))
def front_cover(level, i):
    g = [tf(G6['SKIN'][c], MM[c][i]) for c in ART if Z[c] > level] + [seatz]
    if Z['panel'] > level: g.append(PANELG)
    return unary_union(g)
# visible bits of drive plates (with the solved order), in their own frames -> trimmed away
def visible_local(k, shape_local, key, b):
    out = []
    for i in range(N):
        if key in ART: M_ = Dm(np.array(DP[key][i]))
        else: M_ = P5m(b, i)
        w = mat_aff(shape_local, M_)
        v = w.difference(front_cover(Z[k], i))
        if v.area > 0.05: out.append(mat_aff(v, inv(M_)))
    return unary_union(out).buffer(0.4) if out else Polygon()
EXPORT = {}     # name -> dict(key, Y list of (y0,y1,polys-geometry local), kind)
# 1) drive plates on drive bodies / figure bodies
def drive_plate(k):
    key, b = frame_of(k)
    g = RT[k]['shape'] if k in RT else None
    for (jn, c), S in CL['CUT'].items():
        if c == k: g = g.difference(S)
    if k == 'bar':     # cross-slot for the main shaft (the bar slides past it)
        Os = LineString([(inv(P5m('bar', i)) @ np.r_[V5.W('gear', [0, 0])[i], 1])[:2] for i in range(N)]).buffer(1.5 + 0.5)
        yk = LineString([gr[1] for gr in V5.PARTS['bar'].grooves if gr[0] == 'K1'][0]).buffer(V5.SLOTW / 2)
        win = unary_union([Os, yk]).envelope.buffer(3.5, join_style=2)        # window frame around the cross of yoke slot and shaft slot
        g = g.union(win).difference(Os).difference(yk).buffer(0)
    gl = b2local(g, b) if key in ART else g
    vis = visible_local(k, gl, key, b)
    feats = unary_union([b2local(Point(*h[1]).buffer(h[2] + 1.0), b) if key in ART else Point(*h[1]).buffer(h[2] + 1.0) for h in V5.PARTS[k].holes] +
                        [b2local(LineString(gr[1]).buffer(gr[2] / 2 + 1.0), b) if key in ART else LineString(gr[1]).buffer(gr[2] / 2 + 1.0) for gr in V5.PARTS[k].grooves])
    if vis.intersection(feats).area > 0.5: print('   !! %s: visible area touches its features (%.1f mm2)' % (k, vis.intersection(feats).area))
    gl = gl.difference(vis.difference(feats)).buffer(0)
    pcs = [q for q in getattr(gl, 'geoms', [gl]) if q.area > 1.0]
    if len(pcs) > 1: print('   !! %s: %d pieces after trims' % (k, len(pcs)))
    gl = unary_union(pcs)
    EXPORT[k] = dict(key=key, kind='frame', bodies=[(Ym(k), gl)])
    print('%-7s level %2d  area %6.0f mm2  trimmed %.1f mm2' % (k, Z[k], gl.area, vis.area))
for k in ('torsoB', 'armLB', 'fistLB', 'fistRB', 'bar', 'barF', 'car', 'rod'): drive_plate(k)
# 2) art parts: carrier (v6 carrier + routed extension + material around the new pins) and skin (v6 skin + hidden holes)
EXT = {'nakl': 'nakl', 'braidL': 'braidL', 'braidR': 'braidR', 'lens': 'lens'}
def pt_local_path(k, path):            # pin path in plate k's local frame (art: world16 coordinates)
    if k in ART: return np.array([(inv(MM[k][i]) @ np.r_[path[i], 1])[:2] for i in range(N)])
    key, b = frame_of(k)
    if key in ART:
        return np.array([(inv(MM[key][i]) @ np.r_[path[i], 1])[:2] for i in range(N)])
    return np.array([(inv(P5m(b, i)) @ np.r_[path[i], 1])[:2] for i in range(N)])
newmat = {p: [] for p in ART}; carcut = {p: [] for p in ART}; skincut = {p: [] for p in ART}
REAM = 0.05
for q in PINS:
    r = q['r']
    for role, k in (('owner', q['owner']), ('target', q['target'])) + tuple(('through', t) for t in q['through']):
        if k not in ART: continue
        pp = pt_local_path(k, q['path'])
        moving = np.ptp(pp, 0).max() > 0.05
        geom = LineString(pp) if moving else Point(*pp[16])
        newmat[k].append(geom.buffer(r + 2.0, 16))
        if role != 'owner': carcut[k].append(geom.buffer(r + (0.1 if moving else -REAM), 16))
        # does the pin pass this part's skin? (it does when the pin continues to a plate in front of this one)
        ys0, ys1 = Ys(k); y0, y1 = q['Y']
        if y0 < ys1 - 0.01 and y1 > ys0 + 0.01: skincut[k].append(geom.buffer(r + 0.3, 16))
CARRIER, SKINF = {}, {}
for p in ART:
    base = G6['CARF'][p]
    allow = G6['SKIN'][p].buffer(-0.5).union(PLATE_[p].buffer(-0.5)) if False else None
    ext = bodyshape_w16(EXT[p]) if p in EXT else Polygon()
    allow = unary_union([G6['SKIN'][p].buffer(-0.5), ext.buffer(0.05), G6['CAR'][p].buffer(0.05)])
    add = unary_union(newmat[p]) if newmat[p] else Polygon()
    outside = add.difference(allow)
    if outside.area > 1.0: print('   !! %s: new pin material outside its hidden area: %.1f mm2' % (p, outside.area))
    g = unary_union([G6['CAR'][p], ext, add.intersection(allow)])
    if p in ('lens', 'nakl'): g = g.union(G6['SKIN'][p].buffer(-0.5))      # small arm plates: the carrier follows the whole art outline
    g = g.union(ext.buffer(1.0).intersection(G6['SKIN'][p].buffer(-0.5).union(ext)))   # close the seam between extension and art
    # connect loose pieces with straight webs inside the allowed area
    from shapely.ops import nearest_points
    hid = unary_union([allow, G6['SKIN'][p]])
    for _ in range(6):
        pcs = sorted([q for q in getattr(g, 'geoms', [g]) if q.area > 0.5], key=lambda q: -q.area)
        if len(pcs) <= 1: break
        main = pcs[0]
        for q in pcs[1:]:
            a_, b_ = nearest_points(main, q)
            web = LineString([a_, b_]).buffer(1.8, 8).intersection(hid)
            g = unary_union([g, web])
        g = unary_union([q for q in getattr(g, 'geoms', [g]) if q.area > 0.5])
    pcs = [q for q in getattr(g, 'geoms', [g]) if q.area > 0.5]
    if len(pcs) > 1: print('   !! %s carrier in %d pieces' % (p, len(pcs)), [round(q.area, 1) for q in pcs])
    cuts = [base.symmetric_difference(base) ]
    v6holes = G6['CAR'][p].difference(G6['CARF'][p])          # v6 holes and slots
    g = g.difference(v6holes).difference(unary_union(carcut[p]) if carcut[p] else Polygon()).buffer(0)
    CARRIER[p] = g
    SKINF[p] = G6['SKIN'][p].difference(unary_union(skincut[p])).buffer(0) if skincut[p] else G6['SKIN'][p]
    print('%-7s level %2d  carrier %5.0f mm2 (+%3.0f)  skin holes %.1f mm2' % (p, Z[p], g.area, g.area - G6['CARF'][p].area, G6['SKIN'][p].area - SKINF[p].area))
# skin holes must stay hidden behind plates in front in every frame
for p in ART:
    holes = G6['SKIN'][p].difference(SKINF[p])
    if holes.area < 0.05: continue
    worst = max(tf(holes, MM[p][i]).difference(front_cover(Z[p], i)).area for i in range(N))
    print('   skin holes of %-7s visible up to %.2f mm2' % (p, worst))
# ---------------- export for Fusion ----------------
def polys_of(g):
    out = []
    for q in getattr(g, 'geoms', [g]):
        if q.is_empty or q.area < 0.3 or q.geom_type != 'Polygon': continue
        q = q.simplify(0.05, preserve_topology=True)
        out.append({'ext': np.round(np.array(q.exterior.coords)[:-1], 3).tolist(), 'holes': [np.round(np.array(h.coords)[:-1], 3).tolist() for h in q.interiors if Polygon(h).area > 0.2]})
    return out
def to_loc(p, g): return mat_aff(g, inv(Dm(p16(p))))
from gears7 import involute_gear
GEOM = {}          # comp name -> dict(pose, kind, bodies=[[Y0, Y1, shapely]])
pockets, magnets, decals, CN = [], [], {}, {}
KIND = {'legL': 'leg', 'legR': 'leg', 'braidL': 'hair', 'braidR': 'hair', 'dress': 'dress', 'lens': 'white', 'nakl': 'dark', 'head': 'hair', 'collar': 'white', 'fistL': 'dark', 'fistR': 'dark'}
for p in ART:
    L = Z[p]; nc = '%02d %s каркас' % (L, p); ns = '%02d %s рисунок' % (L, p); CN[p] = nc
    GEOM[nc] = dict(pose=p, kind='frame', bodies=[[*Yc(p), to_loc(p, CARRIER[p])]])
    mh = [m for m in D6['magnets'] if m['comp'] == '%d %s рисунок' % (G6['SLOT'][p], p)]
    holes = unary_union([Point(*m['pt']).buffer(m['r'] + 0.05, 32) for m in mh])
    yb = Ys(p)[1] - 1.0 - 0.05
    sk = to_loc(p, SKINF[p])
    GEOM[ns] = dict(pose=p, kind=KIND[p], bodies=[[Ys(p)[0], yb, sk], [yb, Ys(p)[1], sk.difference(holes)]])
    for m in [m for m in D6['magnets'] if m['comp'].split()[1] == p]:
        if 'каркас' in m['comp']:
            magnets.append({'comp': nc, 'pt': m['pt'], 'r': m['r'], 'Y': [Yc(p)[0], Yc(p)[0] + 1.0], 'pole': m['pole']})
            pockets.append({'comp': nc, 'Y': [Yc(p)[0], Yc(p)[0] + 1.05], 'polys': polys_of(Point(*m['pt']).buffer(m['r'] + 0.05, 32))})
        else:
            magnets.append({'comp': ns, 'pt': m['pt'], 'r': m['r'], 'Y': [Ys(p)[1] - 1.0, Ys(p)[1]], 'pole': m['pole']})
    dc = dict(D6['decals']['%d %s рисунок' % (G6['SLOT'][p], p)]); dc['face_Y'] = Ys(p)[0]; decals[ns] = dc
for k in ('torsoB', 'armLB', 'fistLB', 'fistRB', 'bar', 'barF', 'car', 'rod'):
    e = EXPORT[k]; nm = '%02d %s' % (Z[k], k); CN[k] = nm
    GEOM[nm] = dict(pose=e['key'], kind='lever' if k in ('fistLB', 'fistRB') else 'mech', bodies=[[*Ym(k), e['bodies'][0][1]]])
ab = CN['armLB']; gA = GEOM[ab]['bodies'][0][2]
print('armLB old post hole present:', gA.buffer(0).contains(Point(*POST_LENS_OLD)) is False)
GEOM[ab]['bodies'][0][2] = gA.union(Point(*POST_LENS_OLD).buffer(1.55, 24)).difference(Point(31.366, -10.037).buffer(1.45, 24)).buffer(0)
GEAR = involute_gear(40).difference(Point(0, 0).buffer(1.45, 24))
KP = V5.KP
CRKS = {'gear': GEAR,
        'crank2': unary_union([Point(*KP['K2']).buffer(3.0), Point(0, 0).buffer(4.0)]).convex_hull.difference(Point(0, 0).buffer(1.45)),
        'crank3': Point(*KP['K3']).buffer(RE3).difference(Point(0, 0).buffer(1.45)),
        'cam': V5.PARTS['cam'].shape.difference(Point(0, 0).buffer(1.45))}
for k, g in CRKS.items():
    nm = '%02d %s' % (Z[k], k); CN[k] = nm
    GEOM[nm] = dict(pose='gear', kind='mech', bodies=[[*Ym(k), g]])
O_W = V5.W('gear', [0, 0])[0]
PIN_C = O_W + np.array([0.0, -25.4])            # motor pinion straight below the main shaft (gear 40z m1 + pinion 10z, shift +0.4)
PINION = involute_gear(10, shift=0.4).difference(Point(0, 0).buffer(1.45))
nm = '%02d шестерня мотора' % Z['gear']; CN['pinion'] = nm
GEOM[nm] = dict(pose='pinion', kind='mech', bodies=[[*Ym('gear'), PINION]])
CN['panel'] = '%02d панель' % Z['panel']
GEOM[CN['panel']] = dict(pose=None, kind='wall', bodies=[[*Ym('panel'), PANELG]])
REAR = Polygon([(-62, -62), (62, -62), (62, SEAT(62) - 1.0), (-62, SEAT(-62) - 1.0)])
CN['rear'] = '00 задняя стенка'
GEOM[CN['rear']] = dict(pose=None, kind='wall', bodies=[[*Y_REAR, REAR]])
front = Polygon([(-62, -62), (62, -62), (62, SEAT(62)), (-62, SEAT(-62))]).buffer(-6, join_style=1).buffer(6, join_style=1)
GEOM['%02d стенка сиденья' % (max(LV) + 1)] = dict(pose=None, kind='box', bodies=[[*Y_SEAT, front]])
# carriage: clear the cam sweep below the flat follower face (the face itself stays at YF, so the motion is unchanged)
camsw = unary_union([mat_aff(CRKS['cam'], inv(P5m('car', i)) @ P5m('gear', i)) for i in range(N)]).buffer(0.3)
below = box(-200, -200, 200, V5.YF - 0.05)
gc = GEOM[CN['car']]['bodies'][0][2]
cut = camsw.intersection(below)
print('car: removed %.1f mm2 under the follower face' % gc.intersection(cut).area)
gc = gc.difference(cut).buffer(0)
pcs = [q for q in getattr(gc, 'geoms', [gc]) if q.area > 1.0]
print('car pieces after cam clearance:', len(pcs), [round(q.area, 1) for q in pcs])
GEOM[CN['car']]['bodies'][0][2] = unary_union(pcs)
# torso plate: holes for the d3 posts (pressed, d2.9)
for q in PINS:
    if q['name'].startswith('post torso'):
        GEOM[CN['torsoB']]['bodies'][0][2] = GEOM[CN['torsoB']]['bodies'][0][2].difference(Point(*q['pt']).buffer(1.45, 24)).buffer(0)
# fist levers: groove = pin sweep + 0.15, opened at the far end (spare levers slide on/off the head pin); made by levers7.py
if os.path.exists(OUT + '/levers7.pkl'):
    for k_, g_ in pickle.load(open(OUT + '/levers7.pkl', 'rb')).items():
        if g_ is not None: GEOM[k_]['bodies'][0][2] = g_; print('lever', k_, 'from levers7.pkl')
# ---- pins: steel, pressed into their owner (hole r-0.05 through the owner), running in the others
POUT = []
def own_Y(k):
    if k in ART: return Yc(k)
    if k == 'rear': return Y_REAR
    if k in ('gear', 'crank2', 'crank3', 'cam'): return Ym(k)
    return Yof(k)
for q in PINS:
    if q['name'] == 'K3': continue                    # eccentric strap: no pin
    own = q['owner']; pt = q['pt']; Y = list(q['Y'])
    if q['name'] == 'вал':                            # the main shaft turns with the gear (D-flat), runs in the rear wall
        own = 'gear'; pt = [0.0, 0.0]; Y = [Y[0], Y_REAR[1]]
    o0, o1 = own_Y(own)
    Y = [min(Y[0], o0), max(Y[1], o1)]
    POUT.append(dict(name=q['name'], owner=own, comp=CN[own], pt=[float(pt[0]), float(pt[1])], r=q['r'], Y=[round(Y[0], 3), round(Y[1], 3)]))
for s_, g_ in zip(('Л', 'П'), V5.GUIDE_BAR):         # bar guide pins pressed into the rear wall
    POUT.append(dict(name='направляющая кулисы ' + s_, owner='rear', comp=CN['rear'], pt=np.asarray(g_, float).tolist(), r=1.0, Y=[round(Ym('bar')[0], 3), Y_REAR[1]]))
POUT.append(dict(name='вал мотора', owner='pinion', comp=CN['pinion'], pt=[0.0, 0.0], r=1.5, Y=[Ym('gear')[0], Y_REAR[1] + 1.0]))
# owner holes (press fit) + rear wall holes: main shaft bearing (ream to 3), motor boss, motor screws M1.6
def add_hole(cn, Yr, hole):
    for b in GEOM[cn]['bodies']:
        if b[0] < Yr[1] - 0.01 and b[1] > Yr[0] + 0.01: b[2] = b[2].difference(hole).buffer(0)
for q in POUT:
    if q['owner'] in ('gear', 'pinion') and q['pt'] == [0.0, 0.0]: continue      # already holed (d2.9)
    add_hole(q['comp'], q['Y'], Point(*q['pt']).buffer(q['r'] - 0.05, 24))
add_hole(CN['rear'], Y_REAR, unary_union([Point(*O_W).buffer(1.45, 24), Point(*PIN_C).buffer(2.1, 24),
                                          Point(PIN_C[0] - 4.5, PIN_C[1]).buffer(0.8, 16), Point(PIN_C[0] + 4.5, PIN_C[1]).buffer(0.8, 16)]))
# pins vs magnets of the same part (keep 0.8 mm of plastic between)
for q in POUT:
    for m in magnets:
        if m['comp'].split()[1] != q['comp'].split()[1] or m['comp'].split()[0] != q['comp'].split()[0]: continue
        dd = np.hypot(m['pt'][0] - q['pt'][0], m['pt'][1] - q['pt'][1]) - m['r'] - q['r']
        if dd < 0.8: print('   !! pin %s close to a magnet of %s: %.2f mm' % (q['name'], m['comp'], dd))
comps = {nm: {'pose': c['pose'], 'kind': c['kind'], 'bodies': [{'Y': [b[0], b[1]], 'polys': polys_of(b[2])} for b in c['bodies']]} for nm, c in GEOM.items()}
blocks = [{'name': 'дно', 'x': [-62, 62], 'y': [-64, -62], 'Y': [Y_SEAT[0], Y_REAR[1]]},
          {'name': 'боковина Л', 'x': [-62, -60], 'y': [-62, SEAT(-62) - 1], 'Y': [Y_SEAT[1], Y_REAR[0]]},
          {'name': 'боковина П', 'x': [60, 62], 'y': [-62, SEAT(62) - 1], 'Y': [Y_SEAT[1], Y_REAR[0]]},
          {'name': 'мотор N20', 'x': [PIN_C[0] - 6, PIN_C[0] + 6], 'y': [PIN_C[1] - 5, PIN_C[1] + 5], 'Y': [Y_REAR[1] + 0.05, Y_REAR[1] + 24]}]
pose = {p: DP[p] for p in ART}
for b in ('gear', 'bar', 'car', 'rod'): pose[b] = [[round(float(v), 4) for v in POSE5[b][i]] for i in range(N)]
gear_a = np.array([POSE5['gear'][i][2] for i in range(N)])
pose['pinion'] = [[float(PIN_C[0]), float(PIN_C[1]), float(-4.0 * gear_a[i])] for i in range(N)]
DOUT = {'N': N, 'decal_scale': D6.get('decal_scale', [0.1, 0.1]), 'comps': comps, 'pose': pose, 'pins': POUT, 'magnets': magnets, 'pockets': pockets,
        'blocks': blocks, 'decals': decals, 'levels': {k: int(v) for k, v in Z.items()},
        'depth': [Y_SEAT[0], Y_REAR[1]]}
json.dump(DOUT, open(OUT + '/fig7.json', 'w'), ensure_ascii=False)
pickle.dump(dict(GEOM=GEOM, POUT=POUT, PIN_C=PIN_C, O_W=O_W), open(OUT + '/geom7.pkl', 'wb'))
print('exported', len(comps), 'components,', len(POUT), 'pins,', len(magnets), 'magnets; json %.0f kB' % (os.path.getsize(OUT + '/fig7.json') / 1024))
for q in sorted(POUT, key=lambda q: q['Y'][0] - q['Y'][1])[:14]: print('   %-20s d%.0f  %5.1f mm  in %s' % (q['name'], 2 * q['r'], q['Y'][1] - q['Y'][0], q['comp']))
