import sys,json;sys.path.insert(0,'/home/claude/mech')
from ortools.sat.python import cp_model
Dd=json.load(open('v3layer_data.json'));conf=Dd['conf'];pins=[(a,b,B) for a,b,B,Cc in Dd['pins']];CUTOK=[set(Cc) for a,b,B,Cc in Dd['pins']]
names=sorted(set(['rear','wall','gears']+[a for a,b in conf]+[b for a,b in conf]+[a for a,b,B in pins]+[b for a,b,B in pins]))
FRONT=['legL','legR','lnkLL','lnkLR','torso','armLf','head','fistL','fistR','collar']
ZB=int(sys.argv[1]) if len(sys.argv)>1 else 25;ZF=12
m=cp_model.CpModel();z={}
for k in names:
    if k=='wall': z[k]=m.NewIntVar(0,0,k)
    elif k=='gears': z[k]=m.NewIntVar(-1,-1,k)
    elif k=='rear': z[k]=m.NewIntVar(-ZB-1,-3,k)
    elif k in FRONT: z[k]=m.NewIntVar(1,ZF,k)
    else: z[k]=m.NewIntVar(-ZB,-2,k)
for k in names:
    if k not in FRONT and k not in ('wall','gears','rear'): m.Add(z['rear']<z[k])
SAME={frozenset(x) for x in (('rodAL','eccAL'),('rodAR','eccAR'),('rodK','eccK'))}
for a,b in conf:
    if a in ('wall','rear') or b in ('wall','rear') or frozenset((a,b)) in SAME: continue
    m.Add(z[a]!=z[b])
def lt(a,b): m.Add(z[a]<z[b])
for a,b in [('legL','torso'),('legR','torso'),('lnkLL','torso'),('lnkLR','torso'),('torso','armLf'),('armLf','head'),('head','fistL'),('fistL','fistR'),('fistR','collar'),
            ('braidL','armRb'),('braidR','armRb'),('lnkBR','braidR'),('lnkBL','braidL')]: lt(a,b)
for r,e in (('rodAL','eccAL'),('rodAR','eccAR'),('rodK','eccK')): m.Add(z[r]==z[e])
# cranks are the last element on their shafts (shaft comes from the gear layer -1 backwards); yoke plates sit behind the crank
for e,c in (('eccAR','crkCar'),('eccAL','crkHS2'),('eccK','crkHS2')): lt(c,e)
for c,y in (('crkCar','car'),('crkHS2','hs2'),('crkVS','vs')): lt(y,c)
VIOLS=[];CUTS=[]
for pi_,(a,b,B) in enumerate(pins):
    if a not in ('wall','rear','gears'): m.Add(z[a]!=z[b])
    for c in B:
        if c not in z: continue
        b1=m.NewBoolVar('');b2=m.NewBoolVar('')
        m.Add(z[c]<z[a]).OnlyEnforceIf(b1);m.Add(z[c]<z[b]).OnlyEnforceIf(b1)
        m.Add(z[c]>z[a]).OnlyEnforceIf(b2);m.Add(z[c]>z[b]).OnlyEnforceIf(b2)
        v=m.NewBoolVar('')
        (CUTS if c in CUTOK[pi_] else VIOLS).append((v,pi_,c));m.AddBoolOr([b1,b2,v])
span=[]
for a,b,B in pins:
    d=m.NewIntVar(0,60,'');m.AddAbsEquality(d,z[a]-z[b]);span.append(d)
depth=m.NewIntVar(0,60,'depth');m.Add(depth==-z['rear'])
ftop=m.NewIntVar(0,ZF,'ftop');m.AddMaxEquality(ftop,[z[k] for k in FRONT if k in z])
m.Minimize(10000*sum(v for v,*_ in VIOLS)+100*(depth+ftop)+sum(span)+20*sum(v for v,*_ in CUTS))
s=cp_model.CpSolver();s.parameters.max_time_in_seconds=float(sys.argv[2]) if len(sys.argv)>2 else 90;s.parameters.num_workers=2
r=s.Solve(m);print(s.StatusName(r))
if r in (cp_model.OPTIMAL,cp_model.FEASIBLE):
    Z={k:s.Value(z[k]) for k in names};print('back depth',s.Value(depth),'front',s.Value(ftop));json.dump(Z,open('v3z.json','w'),indent=0)
    print('violations:',[(pins[pi_][0],pins[pi_][1],c) for v,pi_,c in VIOLS if s.Value(v)]);print('cuts:',[(pins[pi_][0],pins[pi_][1],c) for v,pi_,c in CUTS if s.Value(v)])
    json.dump([(pi_,c) for v,pi_,c in CUTS if s.Value(v)],open('v3cuts_used.json','w'))
    for zz in range(min(Z.values()),max(Z.values())+1): print(zz,[k for k in names if Z[k]==zz])
