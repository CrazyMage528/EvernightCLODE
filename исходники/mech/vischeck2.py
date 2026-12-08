import sys,json,pickle;sys.path.insert(0,'/home/claude/mech')
from v3parts import *
from modelcover import ARTB
from cover import RES,X0,Y1,WPX,HPX,rast
MM=dict(np.load('modelmasks.npz'));Z=json.load(open('v3z.json'))
CUT=pickle.load(open('v3cuts.pkl','rb'));used=json.load(open('v3cuts_used.json'))
res={}
for k,pt in PARTS.items():
    if k not in Z: continue
    P,C=pt.poly();S=P.difference(C)
    for pi_,c in used:
        if c==k: S=S.difference(CUT[(pi_,c)])
    cov=np.zeros_like(MM['box'])
    for b in ARTB:
        if Z.get(b,99)>=Z[k]: cov|=MM[b]
    cov|=MM['box']
    worst=0;wf=0
    for i in range(0,N,2):
        m=rast(pt.world(i,S));ker=np.ones((2,2),np.uint8);vis=(m>0)&(cov[i]==0);a=vis.sum()*RES*RES
        if a>worst: worst=a;wf=i
    res[k]=(worst,wf)
tot=0
for k,(a,f) in sorted(res.items(),key=lambda x:-x[1][0]):
    tot+=a
    if a>0.5: print('%-7s z%2d visible %6.1f mm2 (frame %d)'%(k,Z[k],a,f))
print('total',round(tot))
