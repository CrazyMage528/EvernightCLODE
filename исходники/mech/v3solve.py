import sys,json;sys.path.insert(0,'/home/claude/mech')
from ortools.sat.python import cp_model
Dd=json.load(open('v3layer_data.json'));conf=Dd['conf'];pins=[(a,b,B) for a,b,B,Cc in Dd['pins']];CUTOK=[set(Cc) for a,b,B,Cc in Dd['pins']]
names=sorted(set([a for a,b in conf]+[b for a,b in conf]+[a for a,b,B in pins]+[b for a,b,B in pins]))
ZMAX=int(sys.argv[1]) if len(sys.argv)>1 else 30
m=cp_model.CpModel();z={k:m.NewIntVar(0 if k=='wall' else 1,ZMAX,k) for k in names}
m.Add(z['wall']==0)
SAME={frozenset(x) for x in (('rodAL','eccAL'),('rodAR','eccAR'),('rodK','eccK'))}
for a,b in conf:
    if 'wall' in (a,b) or frozenset((a,b)) in SAME: continue
    m.Add(z[a]!=z[b])
def lt(a,b): m.Add(z[a]<z[b])
# art / zone order
for a,b in [('braidL','armRb'),('braidR','armRb'),('armRb','torso'),('torso','armLf'),('armLf','head'),('head','fistL'),('fistL','fistR'),('fistR','collar'),
            ('headL','torso'),('armLb','torso'),('lnkBR','braidR'),('lnkBL','braidL')]: lt(a,b)
for k in ('vs','car','hs2','rock','rodAL','rodAR','rodK','eccAL','eccAR','eccK','crkCar','crkHS2','crkVS','lnkH','lnkLL','lnkLR','lnkBL','lnkBR','lnkFL','lnkFR','headL','armLb','armRb'): lt(k,'torso')
for r,e in (('rodAL','eccAL'),('rodAR','eccAR'),('rodK','eccK')): m.Add(z[r]==z[e])
lt('eccAR','crkCar');lt('eccAL','crkHS2');lt('eccK','crkHS2');lt('crkCar','car');lt('crkHS2','hs2');lt('crkVS','vs')
VIOLS=[]
CUTS=[]
for pi_,(a,b,B) in enumerate(pins):
    if a!='wall': m.Add(z[a]!=z[b])
    for c in B:
        if c not in z: continue
        b1=m.NewBoolVar('');b2=m.NewBoolVar('')
        m.Add(z[c]<z[a]).OnlyEnforceIf(b1);m.Add(z[c]<z[b]).OnlyEnforceIf(b1)
        m.Add(z[c]>z[a]).OnlyEnforceIf(b2);m.Add(z[c]>z[b]).OnlyEnforceIf(b2)
        v=m.NewBoolVar('v_%s_%s_%s'%(a,b,c))
        if c in CUTOK[pi_]: CUTS.append((v,pi_,c))
        else: VIOLS.append((v,a,b,c))
        m.AddBoolOr([b1,b2,v])
top=m.NewIntVar(0,ZMAX,'top');m.AddMaxEquality(top,[z[k] for k in names])
span=[]
for a,b,B in pins:
    d=m.NewIntVar(0,ZMAX,'');m.AddAbsEquality(d,z[a]-z[b]);span.append(d)
m.Minimize(10000*sum(v for v,*_ in VIOLS)+100*top+sum(span)+20*sum(v for v,*_ in CUTS))
s=cp_model.CpSolver();s.parameters.max_time_in_seconds=float(sys.argv[2]) if len(sys.argv)>2 else 60;s.parameters.num_workers=2
r=s.Solve(m);print(s.StatusName(r))
if r in (cp_model.OPTIMAL,cp_model.FEASIBLE):
    Z={k:s.Value(z[k]) for k in names};print('top',s.Value(top));json.dump(Z,open('v3z.json','w'),indent=0)
    print('violations:',[(a,b,c) for v,a,b,c in VIOLS if s.Value(v)]);print('cuts:',[(pins[pi_][0],pins[pi_][1],c) for v,pi_,c in CUTS if s.Value(v)]);json.dump([(pi_,c) for v,pi_,c in CUTS if s.Value(v)],open('v3cuts_used.json','w'))
    for zz in range(s.Value(top)+1): print(zz,[k for k in names if Z[k]==zz])
