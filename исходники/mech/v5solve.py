import sys,os,json,pickle;sys.path.insert(0,'/home/claude/mech')
from ortools.sat.python import cp_model
L=pickle.load(open('v5layer_data.pkl','rb'));VD=pickle.load(open('v5vis_data.pkl','rb'))
names=L['names'];OV=L['OV'];PIERCE=L['PIERCE'];JO=L['JOINTS'];CL=VD['CL']
ZMAX=int(sys.argv[1]) if len(sys.argv)>1 else 40
m=cp_model.CpModel();z={k:m.NewIntVar(0,ZMAX,k) for k in names}
BODY={k:None for k in names}
import v5parts as V
for k in names: BODY[k]=V.PARTS[k].body
ART=[k for k in names if V.PARTS[k].kind=='art']
# distinct layers for overlapping parts and for plates of one body
SAMEZ={frozenset(('cam','car'))}
for (a,b),ar in OV.items():
    if frozenset((a,b)) in SAMEZ: continue
    m.Add(z[a]!=z[b])
for i,a in enumerate(names):
    for b in names[i+1:]:
        if BODY[a]==BODY[b] and BODY[a]!='world': m.Add(z[a]!=z[b])
m.Add(z['cam']==z['car'])
def gt(a,b): m.Add(z[a]>z[b])
for a,b in (('collar','fistR'),('fistR','fistL'),('fistL','head'),('head','lens'),('lens','torso'),('torso','nakl'),('torso','legR'),('legR','legL'),('legL','panel'),('legR','panel')): gt(a,b)
for k in names:
    if k!='boxfront': gt('boxfront',k)
    if k!='rear': gt(k,'rear')
for (a,b),ar in OV.items():
    if 'panel' in (a,b):
        o=b if a=='panel' else a
        if o in ART: gt(o,'panel')
VIOL=[]
# visibility: every hidden point needs an art/box/panel in front
for k,sets in CL.items():
    for S in sets:
        bs=[]
        for c in S:
            if c not in z: continue
            b_=m.NewBoolVar('');m.Add(z[c]>z[k]).OnlyEnforceIf(b_);m.Add(z[c]<=z[k]).OnlyEnforceIf(b_.Not());bs.append(b_)
        if bs:
            v_=m.NewBoolVar('');VIOL.append((v_,'vis',k,tuple(sorted(S))));m.AddBoolOr(bs+[v_])
# joints: members distinct ends; pierced parts outside the span
CUTOK=set()
for ji,J in enumerate(JO):
    if J['kind']=='pin' and set(J['members'])&{'legL','legR'} and 'torsoB' in J['members']: CUTOK.add((ji,'panel'))
spans=[]
for ji,(J,hit) in enumerate(zip(JO,PIERCE)):
    M=J['members']
    if J['kind']=='pin': m.Add(z[M[0]]!=z[M[1]])
    lo=m.NewIntVar(0,ZMAX,'');hi=m.NewIntVar(0,ZMAX,'');m.AddMinEquality(lo,[z[k] for k in M]);m.AddMaxEquality(hi,[z[k] for k in M]);spans.append(hi-lo)
    for c in hit:
        if (ji,c) in CUTOK: continue
        b1=m.NewBoolVar('');b2=m.NewBoolVar('')
        m.Add(z[c]<lo).OnlyEnforceIf(b1);m.Add(z[c]>hi).OnlyEnforceIf(b2);v_=m.NewBoolVar('');VIOL.append((v_,'pierce',tuple(M),c));m.AddBoolOr([b1,b2,v_])
depth=m.NewIntVar(0,ZMAX,'d');m.Add(depth==z['boxfront']-z['rear'])
m.Minimize(10000*sum(v for v,*_ in VIOL)+100*depth+sum(spans))
s=cp_model.CpSolver();s.parameters.max_time_in_seconds=float(sys.argv[2]) if len(sys.argv)>2 else 120;s.parameters.num_workers=4
r=s.Solve(m);print(s.StatusName(r))
if r in (cp_model.OPTIMAL,cp_model.FEASIBLE):
    Z={k:s.Value(z[k]) for k in names};print('layers (rear..front):',s.Value(depth)+1)
    for zz in range(min(Z.values()),max(Z.values())+1): print(zz,[k for k in names if Z[k]==zz])
    json.dump(Z,open('/home/claude/mech/v5z.json','w'),indent=0)
    print('violations:');[print('  ',x[1:]) for x in VIOL if s.Value(x[0])]
