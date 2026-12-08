import sys,json;sys.path.insert(0,'/home/claude/mech');from v3parts import *
import cover2,artsil
from artsil import world_sil
from shapely.geometry import box as sbox
Z=json.load(open('v3z.json'))
ARTOF={'torso':'p_платье_wb','head':'g_голова','armLf':'линза','armRb':'накладка','collar':'g_воротник','fistL':'g_рука_Л','fistR':'g_рука_П','legL':'лист_нога_Л','legR':'лист_нога_П','braidL':'лист_коса_Л','braidR':'лист_коса_П'}
BOXP=sbox(-62,-75,62,-10)
SOL={k:(lambda P,C:P.difference(C))(*pt.poly()) for k,pt in PARTS.items()}
res={}
for k in PARTS:
    if k not in Z: continue
    worst=0;wf=0
    for i in range(0,N,2):
        front=[world_sil(ARTOF[b],i) for b in ARTOF if b in Z and Z[b]>=Z[k] and not (b==k and False)]
        cov=unary_union(front+[BOXP]);v=PARTS[k].world(i,SOL[k]).difference(cov.buffer(0.3))
        if v.area>worst: worst=v.area;wf=i
    res[k]=(worst,wf)
for k,(a,f) in sorted(res.items(),key=lambda x:-x[1][0]):
    if a>0.5: print('%-7s z%2d visible %6.1f mm2 (frame %d)'%(k,Z[k],a,f))
