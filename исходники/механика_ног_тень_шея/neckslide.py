# What the eye sees: how far the neck (drawn on the collar) slides under the chin, in head coordinates. CAD vs old vs new.
import numpy as np, json
exec(open('collarfit.py').read().split("best = []")[0])          # gives Ms (CAD collar motions), auth, Dm
V5 = json.load(open('/home/claude/work/cad_V5legs.json'))['drv']; V3 = json.load(open('/home/claude/work/cad_V5lc3.json'))['drv']
rel = lambda D, k, i: Dm(D[k][i]) @ np.linalg.inv(Dm(D[k][16]))
pts = [(-2, 59), (4, 58), (10, 59)]                                 # neck top under the chin (pose 16, world mm)
def slide(Hm, Cm):
    out = []
    for i in fr:
        Rr = np.linalg.inv(Hm(i)) @ Cm(i)                           # collar in head coordinates
        out.append([np.linalg.norm((Rr @ np.r_[p, 1])[:2] - np.r_[p]) for p in pts])
    return np.array(out)
cad = slide(lambda i: rel(auth, 'headN', i), lambda i: Ms[i])
old = slide(lambda i: rel(V5, 'headN', i), lambda i: rel(V5, 'armR', i))
new = slide(lambda i: rel(V5, 'headN', i), lambda i: rel(V3, 'collar', i))
# relative displacement vectors, to compare direction too
def vec(Hm, Cm): return np.array([[(np.linalg.inv(Hm(i)) @ Cm(i) @ np.r_[p, 1])[:2] - p for p in pts] for i in fr])
vc = vec(lambda i: rel(auth, 'headN', i), lambda i: Ms[i]); vo = vec(lambda i: rel(V5, 'headN', i), lambda i: rel(V5, 'armR', i)); vn = vec(lambda i: rel(V5, 'headN', i), lambda i: rel(V3, 'collar', i))
for n, s, v in (('CAD', cad, vc), ('old (collar on right arm)', old, vo), ('new (torso pivot + head pin)', new, vn)):
    e = np.linalg.norm(v - vc, axis=2)
    print('%-30s neck slides under chin up to %.1f mm | differs from CAD: mean %.2f, max %.2f mm' % (n, s.max(), e.mean(), e.max()))
