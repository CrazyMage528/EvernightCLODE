# With the solved order: how much of each drive plate (or art extension) is visible in the worst frame?
import sys; sys.path.insert(0, '/home/claude/drive')
exec(open('/home/claude/drive/layout7.py').read().split('# ---- visibility samples')[0])
Z = pickle.load(open('/home/claude/drive/levels7.pkl', 'rb'))
PANELG_ = PANELG
res = {}
for k in names:
    if PL[k]['kind'] == 'fixed': continue
    worst = (0, None, None)
    for i in range(N):
        g = PL[k]['fn'](i)
        if PL[k]['kind'] == 'art': g = g.difference(tf(G6['SKIN'][PL[k]['art']], MM[PL[k]['art']][i]).buffer(0.2))
        front = [tf(G6['SKIN'][PL[c]['art']], MM[PL[c]['art']][i]) for c in names if PL[c]['kind'] == 'art' and Z[c] > Z[k]]
        if Z['panel'] > Z[k]: front.append(PANELG_)
        front.append(seat)
        v = g.difference(unary_union(front))
        if v.area > worst[0]: worst = (v.area, i, v)
    res[k] = worst
    if worst[0] > 0.2: print('%-7s level %2d visible up to %.1f mm2 (frame %d) at %s' % (k, Z[k], worst[0], worst[1], np.round(worst[2].centroid.coords[0], 1)))
pickle.dump({k: (v[0], v[1], v[2]) for k, v in res.items()}, open('/home/claude/drive/vis7.pkl', 'wb'))
