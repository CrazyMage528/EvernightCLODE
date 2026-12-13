# Point painted on the author's thigh (lower edge of the shadow, on the leg centre line) vs the same leg point moved by our drivers
import json, numpy as np
T = json.load(open('track.json'))['L']
ours = json.load(open('/home/claude/work/cad_V5v.json'))['drv']; auth = json.load(open('/home/claude/work/cad.json'))['drv']
def w(X, Y): return np.array([(X - 380) / 5, (730 - Y) / 5])
def Dm(p): a = np.radians(p[2]); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, p[0]], [s, c, p[1]], [0, 0, 1.]])
E = {o['i']: w(o['kx'] * o['edge'] + o['bx'], o['edge']) for o in T if o and o['edge'] is not None}
H = {o['i']: w(o['kx'] * o['ytop'] + o['bx'], o['ytop']) for o in T if o}
ref = 16; E16 = np.r_[E[ref], 1]
print('frame | painted point on the author leg (world mm) | same leg point moved by OUR legLg | by author drivers legL(cad.json) | diff ours-author video (mm)')
diffs = []
for i in sorted(E):
    po = (Dm(ours['legLg'][i]) @ np.linalg.inv(Dm(ours['legLg'][ref])) @ E16)[:2]
    pa = (Dm(auth['legL'][i]) @ np.linalg.inv(Dm(auth['legL'][ref])) @ E16)[:2]
    d = po - E[i]; diffs.append((i, *d, *(pa - E[i])))
    if i % 3 == 0: print('%3d   (%6.1f %6.1f)   (%6.1f %6.1f)   (%6.1f %6.1f)   dx %+5.1f dy %+5.1f' % (i, *E[i], *po, *pa, *d))
D = np.array(diffs); print('ours vs video: |d| mean %.1f max %.1f mm;  vertical dy range %.1f..%.1f' % (np.hypot(D[:, 1], D[:, 2]).mean(), np.hypot(D[:, 1], D[:, 2]).max(), D[:, 2].min(), D[:, 2].max()))
print('cad.json vs video: |d| mean %.1f max %.1f mm; dy range %.1f..%.1f' % (np.hypot(D[:, 3], D[:, 4]).mean(), np.hypot(D[:, 3], D[:, 4]).max(), D[:, 4].min(), D[:, 4].max()))
np.save('diffs.npy', D)
