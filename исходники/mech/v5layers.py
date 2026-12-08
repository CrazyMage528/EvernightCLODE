# layering data for v5: per-frame overlaps between parts, joint piercing lists
import sys,os,json,pickle;sys.path.insert(0,'/home/claude/mech')
import numpy as np,v5parts as V
from shapely.geometry import Point
from shapely.prepared import prep
N=V.N;names=list(V.PARTS);FR=range(0,N,2)
WG={k:[V.PARTS[k].world(i) for i in range(N)] for k in names}
# overlap pairs (any frame, area > 0.5 mm2)
OV={}
for a_i,a in enumerate(names):
    for b in names[a_i+1:]:
        if V.PARTS[a].body==V.PARTS[b].body and V.PARTS[a].body!='world': continue
        m=max(WG[a][i].intersection(WG[b][i]).area for i in FR)
        if m>0.5: OV[(a,b)]=m
# piercing: other parts that contain the joint point (with its radius + 0.3) at some frame
PIERCE=[]
for J in V.JOINTS:
    hit={}
    for c in names:
        if c in J['members']: continue
        d=min(WG[c][i].distance(Point(*J['path'][i])) if not WG[c][i].contains(Point(*J['path'][i])) else -1 for i in range(N))
        if d<J['r']+0.3: hit[c]=round(float(d),2)
    PIERCE.append(hit)
pickle.dump(dict(names=names,OV=OV,PIERCE=PIERCE,JOINTS=[{k:v for k,v in J.items() if k in ('kind','members','ends','body','r')} for J in V.JOINTS]),open('/home/claude/mech/v5layer_data.pkl','wb'))
print(len(OV),'overlapping pairs');
for J,h in zip(V.JOINTS,PIERCE): print(J['kind'],J['members'],'pierces',h)
