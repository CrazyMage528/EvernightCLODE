# Drive features on the figure carriers: where are they relative to each part's art (pose 16)?
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
i16 = 16
def w16(body, pt): return W5(body, pt)[i16]
F = {
 'dress': {'head pivot': w16('torso', PIN['head_t']), 'shoulder L': w16('torso', PIN['armL_t']), 'shoulder R': w16('torso', PIN['armR_t'])},
 'head': {'pivot': w16('head', PIN['head_h']), 'pin to car hQ': w16('head', P2('hQ')), 'braid L pivot': w16('head', PIN['brL_h']), 'braid R pivot': w16('head', PIN['brR_h'])},
 'lens': {'shoulder': w16('armL', PIN['armL_a']), 'elbow': w16('armL', PIN['elL_a']), 'pin to bar aLQ': w16('armL', P2('aLQ'))},
 'nakl': {'shoulder': w16('armR', PIN['armR_a']), 'elbow': w16('armR', PIN['elR_a']), 'pin to bar aRQ': w16('armR', P2('aRQ'))},
 'fistL': {'elbow': w16('fistL', PIN['elL_f'])}, 'fistR': {'elbow': w16('fistR', PIN['elR_f'])},
 'braidL': {'pivot': w16('braidL', PIN['brL_b']), 'pin to rod': w16('braidL', P2('bLQ'))},
 'braidR': {'pivot': w16('braidR', PIN['brR_b']), 'pin to rod': w16('braidR', P2('bRQ'))},
}
for part, fs in F.items():
    art = G6['SKIN'][part] if part not in ('legL', 'legR') else G6['SKIN'][part]
    for n_, pt in fs.items():
        d = art.exterior.distance(Point(pt)) * (1 if art.contains(Point(pt)) else -1)
        print('%-7s %-15s (%6.1f, %6.1f)  %s %.1f mm' % (part, n_, pt[0], pt[1], 'inside art by' if d >= 0 else 'OUTSIDE art by', abs(d)))
pickle.dump(F, open('/home/claude/drive/feat16.pkl', 'wb'))
