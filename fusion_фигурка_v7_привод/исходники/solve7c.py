import sys, pickle, numpy as np
from ortools.sat.python import cp_model
D = pickle.load(open('/home/claude/drive/layout7_data.pkl', 'rb'))
CL = pickle.load(open('/home/claude/drive/classify7.pkl', 'rb'))
names, J, hits, over, VIS, ORDER, kinds = D['names'], D['J'], D['hits'], D['over'], D['VIS'], D['ORDER'], D['kinds']
ZMAX = int(sys.argv[1]) if len(sys.argv) > 1 else 24
m = cp_model.CpModel()
z = {k: m.NewIntVar(1, ZMAX, k) for k in names}
z['rear'] = m.NewConstant(0)
arts = [k for k in names if kinds[k] == 'art']
for a, b in ORDER: m.Add(z[a] < z[b])
SAME = [('cam', 'car'), ('crank3', 'rod')]   # the carriage foot rides on the cam; the rod strap rides on the eccentric
for a, b in over:
    if (a, b) in SAME or (b, a) in SAME: continue
    m.Add(z[a] != z[b])
for a, b in SAME: m.Add(z[a] == z[b])
for a in ('legL', 'legR', 'dress'): m.Add(z['panel'] < z[a])
m.Add(z['dress'] < z['fistRB']); m.Add(z['fistRB'] < z['head'])
JB = {jj['name']: jj for jj in J}

VI = []
for (jn, c) in hits:
    if (jn, c) in CL['CUT']: continue
    jj = JB[jn]; A, B, C = z[jj['a']], z[jj['b']], z[c]
    b1, b2 = m.NewBoolVar(''), m.NewBoolVar('')
    mn = m.NewIntVar(0, ZMAX, ''); mx = m.NewIntVar(0, ZMAX, ''); m.AddMinEquality(mn, [A, B]); m.AddMaxEquality(mx, [A, B])
    v = m.NewBoolVar('x_%s_%s' % (jn, c)); VI.append((v, 'cross', jn, c))
    m.Add(C <= mn).OnlyEnforceIf(b1); m.Add(C >= mx).OnlyEnforceIf(b2); m.AddBoolOr([b1, b2, v])
# gear axle: plates that ever cover the axle point sit in front of the gear (checked via geometry below)

nvis = 0
for k, S in VIS:
    if not S: continue
    bs = []
    for c in S:
        b = m.NewBoolVar(''); m.Add(z[c] > z[k]).OnlyEnforceIf(b); m.Add(z[c] <= z[k]).OnlyEnforceIf(b.Not()); bs.append(b)
    v = m.NewBoolVar(''); VI.append((v, 'vis', k, tuple(sorted(S)))); m.AddBoolOr(bs + [v]); nvis += 1
depth = m.NewIntVar(0, ZMAX, 'depth'); m.AddMaxEquality(depth, [z[k] for k in names])
spans = []
for jj in J:
    s = m.NewIntVar(0, ZMAX, ''); m.AddAbsEquality(s, z[jj['a']] - z[jj['b']]); spans.append(s)
m.Minimize(sum(v for v, *_ in VI) * 100000 + depth * 1000 + sum(spans))
sv = cp_model.CpSolver(); sv.parameters.max_time_in_seconds = 240; sv.parameters.num_workers = 2
r = sv.Solve(m)
print('status', sv.StatusName(r), 'visibility clauses', nvis)
if r in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    Z = {k: sv.Value(z[k]) for k in names}
    bad = [x[1:] for x in VI if sv.Value(x[0])]
    print('violations:', len(bad)); [print('   ', b_) for b_ in bad[:40]]
    print('levels used:', len(set(Z.values())), 'max level', max(Z.values()))
    for lv in sorted(set(Z.values())): print('  %2d: %s' % (lv, ', '.join(k for k in names if Z[k] == lv)))
    print('joint spans:', {jj['name']: abs(Z[jj['a']] - Z[jj['b']]) if jj['a'] in Z and jj['b'] in Z else None for jj in J})
    pickle.dump(Z, open('/home/claude/drive/levels7.pkl', 'wb'))
