# 2D check of every pin against every plate it passes (same Y), all frames
exec(open('/home/claude/drive/check7.py').read().split('COVER_KINDS =')[0])
B = []
for nm, c in d['comps'].items():
    for b in c['bodies']:
        B.append((nm, c['pose'], b['Y'], poly(b)))
out = {}
for q in d['pins']:
    pc = C[q['comp']]['pose']
    for nm, pose, Y, g in B:
        if nm == q['comp']: continue
        if not (q['Y'][0] < Y[1] - 0.01 and q['Y'][1] > Y[0] + 0.01): continue
        for i in range(N):
            cp = place(Point(*q['pt']).buffer(q['r'], 32), d['pose'][pc][i] if pc else None)
            gg = place(g, d['pose'][pose][i] if pose else None)
            a = gg.intersection(cp).area
            if a > 0.01:
                k = (q['name'], nm); out.setdefault(k, []).append((round(a, 2), i))
for k, v in sorted(out.items()):
    print('%-22s x %-22s frames %2d  max %.2f mm2 (frame %d)' % (k[0], k[1], len(v), max(v)[0], max(v)[1]))
