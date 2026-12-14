import sys; sys.path.insert(0, '/home/claude/drive')
exec(open('/home/claude/drive/geom7.py').read().split('# ---------------- export for Fusion ----------------')[0])
G = pickle.load(open(OUT + '/geom7.pkl', 'rb'))
lensC = G['GEOM'][CN_ := '%02d lens каркас' % Z['lens']]['bodies'][0][2] if False else None
