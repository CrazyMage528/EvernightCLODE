exec(open('/home/claude/drive/check7.py').read().split('COVER_KINDS =')[0])
B = []
for nm, c in d['comps'].items():
    for b in c['bodies']:
        B.append((nm, c['pose'], b['Y'], poly(b)))
for bl in d['blocks']:
    B.append(('корпус ' + bl['name'], None, bl['Y'], box(bl['x'][0], bl['y'][0], bl['x'][1], bl['y'][1])))
out = {}
pairs = [(i, j) for i in range(len(B)) for j in range(i + 1, len(B)) if B[i][0] != B[j][0] and B[i][2][0] < B[j][2][1] - 0.01 and B[j][2][0] < B[i][2][1] - 0.01]
print('pairs', len(pairs))
for i, j in pairs:
    for f in range(N):
        a = place(B[i][3], d['pose'][B[i][1]][f] if B[i][1] else None); b = place(B[j][3], d['pose'][B[j][1]][f] if B[j][1] else None)
        if not a.intersects(b): continue
        ar = a.intersection(b).area
        if ar > 0.01: out.setdefault((B[i][0], B[j][0]), []).append((round(ar, 2), f))
for k, v in out.items(): print(k, len(v), max(v))
