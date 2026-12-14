# Depth layout of the drive behind the v6 figure (CP-SAT).
# Figure slots are fixed (0 braids .. 4 collar+fists); the back panel sits at -0.5; drive plates get levels -1..-K.
# A pin/axle between two plates must not cross any third plate that sits at a level strictly between them.
import sys; sys.path.insert(0, '/home/claude/drive')
from model7 import *
from ortools.sat.python import cp_model
import itertools
# ---- drive plates (v5 construction); torso back plate rebuilt without the old leg grooves
KP = V5.KP; Pb = np.array([p5['Pbx'], p5['Pby']])
tb = V5.Part('torsoB', 'torso', 'mech').hole('P', Pb).groove('K2', V5.path_in('torso', 'gear', KP['K2']))
tb.shape = tb.solid(); V5.PARTS['torsoB'] = tb
BACK = ['gear', 'cam', 'bar', 'car', 'rod', 'torsoB', 'headB', 'armLB', 'fistLB', 'fistRB']
FG = (P2('fLG') + P2('fRG')) / 2
J = []   # (name, a, b, body, pt, r, allowed-through)
def j(name, a, b, body, pt, r=1.0, allow=()): J.append(dict(name=name, a=a, b=b, path=W5(body, pt), r=r, allow=set(allow)))
for k, b in (('K1', 'bar'), ('K2', 'torsoB'), ('K3', 'rod')): j(k, 'gear', b, 'gear', KP[k])
j('axle', 'rear', 'gear', 'gear', [0, 0], r=1.5, allow={'cam'})
j('Gd', 'bar', 'rod', 'bar', [p5['gdx'], p5['gdy']])
for n_, cp_ in enumerate(V5.CARPIN_BAR): j('cp%d' % n_, 'bar', 'car', 'bar', cp_)
for n_, g_ in enumerate(V5.GUIDE_BAR): J.append(dict(name='gb%d' % n_, a='rear', b='bar', path=np.repeat(g_[None], N, 0), r=1.0, allow=set()))
j('P', 'car', 'torsoB', 'torso', Pb)
j('hQ', 'headB', 'car', 'head', P2('hQ'))
j('fG-L', 'headB', 'fistLB', 'head', FG); j('fG-R', 'headB', 'fistRB', 'head', FG)
j('aLQ', 'armLB', 'bar', 'armL', P2('aLQ'))
j('aRQ', 'nakl', 'bar', 'armR', P2('aRQ'))
j('elbowL', 'fistL', 'fistLB', 'fistL', PIN['elL_f'], allow={'lens'})
j('elbowR', 'fistR', 'fistRB', 'fistR', PIN['elR_f'], allow={'nakl'})
j('braidL piv', 'braidL', 'headB', 'head', PIN['brL_h']); j('braidR piv', 'braidR', 'headB', 'head', PIN['brR_h'])
j('braidL pin', 'braidL', 'rod', 'braidL', P2('bLQ')); j('braidR pin', 'braidR', 'rod', 'braidR', P2('bRQ'))
j('head piv', 'dress', 'head', 'torso', PIN['head_t']); j('armL piv', 'dress', 'lens', 'torso', PIN['armL_t']); j('armR piv', 'dress', 'nakl', 'torso', PIN['armR_t'])
ALL = FIG + BACK + ['rear', 'panel']
FR = range(0, N, 2)
SH = {}
for i in FR:
    for k in BACK: SH[(k, i)] = wshape5(k, i)
    for k in FIG: SH[(k, i)] = wfig(k, i)
REAR = box(-62, -64, 62, 30)                            # rear wall region (sized later)
CLR = 0.6
hits = {}
for jj in J:
    for c in FIG + BACK:
        if c in (jj['a'], jj['b']) or c in jj['allow']: continue
        d = min(SH[(c, i)].distance(Point(jj['path'][i])) for i in FR)
        if d < jj['r'] + CLR: hits[(jj['name'], c)] = d
over = set()
for a, b in itertools.combinations(BACK, 2):
    if any(SH[(a, i)].intersection(SH[(b, i)]).area > 0.3 for i in FR): over.add((a, b))
print('joints', len(J), '| joint/plate conflicts if stacked between:', len(hits), '| overlapping drive plate pairs:', len(over))
# ---- CP-SAT
KMAX = 10
m = cp_model.CpModel()
L = {k: m.NewIntVar(-KMAX, -1, k) for k in BACK}
def lv(k):
    if k in L: return L[k]
    if k == 'rear': return -(KMAX + 1)
    if k == 'panel': return None
    return int(LEVEL_FIG[k] * 2) // 2 if False else int(LEVEL_FIG[k])
for a, b in over: m.Add(L[a] != L[b])
depth = m.NewIntVar(1, KMAX, 'depth')
for k in BACK: m.Add(-L[k] <= depth)
viol = []
for (jn, c), d in hits.items():
    jj = next(x for x in J if x['name'] == jn)
    A, B, C = lv(jj['a']), lv(jj['b']), lv(c)
    # C strictly between A and B is forbidden
    if all(isinstance(x, int) for x in (A, B, C)):
        if min(A, B) < C < max(A, B): viol.append((jn, c, round(d, 1)))
        continue
    b1 = m.NewBoolVar(''); b2 = m.NewBoolVar('')
    # C > min(A,B) and C < max(A,B) must not both hold: enforce (C <= A or C <= B) or (C >= A and C >= B)
    lo = m.NewBoolVar(''); hi = m.NewBoolVar('')
    m.Add(C <= A).OnlyEnforceIf(lo) if not isinstance(A, int) or not isinstance(C, int) else None
    # simpler: C not strictly between -> (C <= min) or (C >= max)
    mn = m.NewIntVar(-KMAX - 1, 5, ''); mx = m.NewIntVar(-KMAX - 1, 5, '')
    m.AddMinEquality(mn, [A, B]); m.AddMaxEquality(mx, [A, B])
    m.Add(C <= mn).OnlyEnforceIf(b1); m.Add(C >= mx).OnlyEnforceIf(b2); m.AddBoolOr([b1, b2])
# shorter pins: sum of level gaps
gaps = []
for jj in J:
    A, B = lv(jj['a']), lv(jj['b'])
    if A is None or B is None or (isinstance(A, int) and isinstance(B, int)): continue
    g = m.NewIntVar(0, 20, ''); m.AddAbsEquality(g, A - B); gaps.append(g)
m.Minimize(depth * 100 + sum(gaps))
s = cp_model.CpSolver(); s.parameters.max_time_in_seconds = 60; s.parameters.num_workers = 2
r = s.Solve(m)
print('status', s.StatusName(r), 'fixed-level violations:', viol)
if r in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    LV = {k: s.Value(L[k]) for k in BACK}
    print('drive layers needed:', s.Value(depth))
    for lvl in sorted(set(LV.values()), reverse=True): print('  level %d: %s' % (lvl, [k for k in BACK if LV[k] == lvl]))
    pickle.dump({'LV': LV, 'J': J, 'hits': hits, 'over': over}, open('/home/claude/drive/layer7.pkl', 'wb'))
