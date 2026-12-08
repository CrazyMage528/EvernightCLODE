# always-hidden region of every body (optimistic: any art covers), in the body frame
import sys,os,pickle;sys.path.insert(0,'/home/claude/mech')
import numpy as np,v5parts as V
from shapely.ops import unary_union
from shapely import affinity
N=V.N
ARTS=['torso','head','collar','lens','nakl','fistL','fistR','legL','legR','braidL','braidR']
def cover(i,excl=()):
    return unary_union([V.wgeom(V.ART[k],V.POSE[V.PARTS[k].body][i]) for k in ARTS if k not in excl]+[V.PARTS['boxfront'].shape,V.PARTS['panel'].shape])
CV=[cover(i) for i in range(N)]
H={}
for b in ('bar','car','rod','torso','head','armL','armR','fistL','fistR','legL','legR','braidL','braidR'):
    g=None
    for i in range(N):
        P_=V.POSE[b][i];loc=affinity.rotate(affinity.translate(CV[i],-P_[0],-P_[1]),-P_[2],origin=(0,0))
        g=loc if g is None else g.intersection(loc)
    H[b]=g.buffer(0);print(b,'hidden area %.0f'%H[b].area,flush=True)
pickle.dump(H,open('/home/claude/mech/v5hidden.pkl','wb'))
