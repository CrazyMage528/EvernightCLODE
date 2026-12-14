# Which pin-through-plate conflicts can be fixed by a relief cut (hidden plate, cut misses its own features and keeps it in one piece)?
import sys; sys.path.insert(0, '/home/claude/drive')
exec(open('/home/claude/drive/layout7.py').read().split('# ---- visibility samples')[0])
def to_body(b, i, pt):
    P = POSE5[b][i]; return V5.rot(-np.radians(P[2])) @ (np.asarray(pt) - P[:2])
FEAT = {}
def feats_of(k):
    if k in CRK: return CRK[k] if k == 'crank3' else Point(0, 0).buffer(3.0).union(unary_union([Point(*KP[q]).buffer(3.0) for q in ('K1', 'K2', 'K3')]))
    pt = V5.PARTS[k]
    g = [Point(*h[1]).buffer(max(h[3], h[2] + 1.2), 24) for h in pt.holes] + [Point(*q_[1]).buffer(max(q_[2], V5.PIN_R + 1.2), 24) for q_ in pt.pins]
    wl = 1.4 if k in ('fistLB', 'fistRB') else V5.WALL
    g += [LineString(g_[1]).buffer(g_[2] / 2 + wl, 16) if np.ptp(g_[1], 0).max() > 1e-3 else Point(*g_[1][0]).buffer(g_[2] / 2 + wl) for g_ in pt.grooves]
    g += [e for e in pt.extra]
    return unary_union(g) if g else Polygon()
BODY = {k: RT[k]['body'] for k in RT}; BODY.update(gear='gear', cam='gear', crank2='gear', crank3='gear')
SHAPE = {k: RT[k]['shape'] for k in RT}; SHAPE.update(CRK)
CUT = {}; HARD = {}
for (jn, c) in hits:
    jj = next(x for x in J if x['name'] == jn)
    if PL[c]['kind'] == 'fixed': HARD[(jn, c)] = 'panel'; continue
    if PL[c]['kind'] == 'art':
        skinhit = any(SKIN[(PL[c]['art'], i)].distance(Point(jj['path'][i])) < jj['r'] + CLR for i in FR)
        if skinhit or c not in RT: HARD[(jn, c)] = 'art'; continue
    b = BODY[c]
    S = unary_union([Point(*to_body(b, i, jj['path'][i])).buffer(jj['r'] + CLR + 0.3, 16) for i in range(N)])
    F = feats_of(c); sh = SHAPE[c]
    if S.intersection(F).area > 0.2: HARD[(jn, c)] = 'hits its own feature'; continue
    rest = sh.difference(S)
    pcs = [q for q in getattr(rest, 'geoms', [rest]) if q.area > 1]
    main = max(pcs, key=lambda q: q.area) if pcs else None
    lost = F.intersection(sh).difference(main.buffer(0.01)).area if main is not None else 1e9
    if lost > 0.5: HARD[(jn, c)] = 'cut splits the plate'; continue
    CUT[(jn, c)] = S
print('crossings: %d cuttable, %d hard' % (len(CUT), len(HARD)))
for k, v in sorted(HARD.items()): print('  hard', k, v)
pickle.dump({'CUT': CUT, 'HARD': HARD}, open('/home/claude/drive/classify7.pkl', 'wb'))
