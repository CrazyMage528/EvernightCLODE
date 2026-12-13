import numpy as np, json, sys
exec(open('collarfit.py').read().split("best = []")[0])
V5 = json.load(open('/home/claude/work/cad_V5legs.json'))['drv']
rel = lambda D, k, i: Dm(D[k][i]) @ np.linalg.inv(Dm(D[k][16]))
NECK = [(-2, 59), (4, 58), (10, 59)]; BODY = [(-15, 20), (5, 20), (-15, 35), (5, 35)]
for f in sys.argv[1:]:
    D = json.load(open(f))['drv']; k = 'collar' if 'collar' in D else 'armR'
    n = [np.linalg.norm(((np.linalg.inv(rel(V5, 'headN', i)) @ rel(D, k, i) - np.linalg.inv(rel(auth, 'headN', i)) @ Ms[i]) @ np.r_[p, 1])[:2]) for i in fr for p in NECK]
    b = [np.linalg.norm(((rel(D, k, i) - Ms[i]) @ np.r_[p, 1])[:2]) for i in fr for p in BODY]
    a = [abs(np.degrees(np.arctan2(*(rel(D, k, i)[[1, 0], 0]))) - np.degrees(np.arctan2(*(Ms[i][[1, 0], 0])))) for i in fr]
    print('%-40s neck vs chin: mean %.2f max %.2f mm | collar in world: mean %.2f max %.2f mm | angle mean %.1f max %.1f°' % (f.split('/')[-1], np.mean(n), np.max(n), np.mean(b), np.max(b), np.mean(a), np.max(a)))
