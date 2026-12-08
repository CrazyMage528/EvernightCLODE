# route connecting webs of every plate inside its always-hidden region (grid shortest paths), MST over routed costs
import sys,os,pickle;sys.path.insert(0,'/home/claude/mech')
os.environ['NOROUTE']='1'
import numpy as np,v5parts as V
from shapely.geometry import Point,LineString,Polygon
from shapely.ops import unary_union
from shapely import affinity,contains_xy
from skimage.graph import route_through_array
from scipy.sparse.csgraph import minimum_spanning_tree
N=V.N
ARTS=['torso','head','collar','lens','nakl','fistL','fistR','legL','legR','braidL','braidR']
def cover(i): return unary_union([V.wgeom(V.ART[k],V.POSE[V.PARTS[k].body][i]) for k in ARTS]+[V.PARTS['boxfront'].shape,V.PARTS['panel'].shape])
CV=[cover(i) for i in range(N)]
HB={}
def hidden_body(b):
    if b in HB: return HB[b]
    g=None
    for i in range(N):
        P_=V.POSE[b][i];loc=affinity.rotate(affinity.translate(CV[i],-P_[0],-P_[1]),-P_[2],origin=(0,0));g=loc if g is None else g.intersection(loc)
    HB[b]=g.buffer(0);return HB[b]
STEP=0.5
def route(k):
    pt=V.PARTS[k];H=hidden_body(pt.body)
    nodes=[h[1] for h in pt.holes]+[q_[1] for q_ in pt.pins]+[g_[1][len(g_[1])//2] for g_ in pt.grooves]
    if pt.art is not None: nodes.append(np.array(pt.art.buffer(-2).representative_point().coords[0]))
    for e in pt.extra: nodes.append(np.array(e.representative_point().coords[0]))
    Pm=np.array(nodes);x0,y0=Pm.min(0)-40;x1,y1=Pm.max(0)+40
    xs=np.arange(x0,x1,STEP);ys=np.arange(y0,y1,STEP);gx,gy=np.meshgrid(xs,ys)
    F=contains_xy(H.buffer(-(V.BARW/2+0.3)),gx.ravel(),gy.ravel()).reshape(gx.shape)
    cost=np.where(F,1.0,400.0)
    toij=lambda p:(int(np.clip(round((p[1]-y0)/STEP),0,F.shape[0]-1)),int(np.clip(round((p[0]-x0)/STEP),0,F.shape[1]-1)))
    n=len(Pm);C=np.zeros((n,n));PATHS={}
    for i in range(n):
        for j in range(i+1,n):
            path,c=route_through_array(cost,toij(Pm[i]),toij(Pm[j]),fully_connected=True,geometric=True);C[i,j]=C[j,i]=c;PATHS[(i,j)]=path
    mst=minimum_spanning_tree(C).toarray();lines=[];bad=0
    for i,j in zip(*np.nonzero(mst)):
        a,b=min(i,j),max(i,j);path=PATHS[(a,b)]
        pts=np.array([(x0+jj*STEP,y0+ii*STEP) for ii,jj in path]);pts[0]=Pm[a];pts[-1]=Pm[b]
        bad+=sum(not F[ii,jj] for ii,jj in path)*STEP
        lines.append(np.array(LineString(pts).simplify(0.5).coords))
    # features sticking out of the hidden region
    feats=unary_union([Point(*h[1]).buffer(max(h[3],h[2]+0.8),24) for h in pt.holes]+[Point(*q_[1]).buffer(q_[2],24) for q_ in pt.pins]+[LineString(g_[1]).buffer(g_[2]/2+V.WALL,16) for g_ in pt.grooves])
    out_=feats.difference(H).area if not feats.is_empty else 0
    return dict(lines=lines,clip=H.buffer(-0.3),bad=bad,feat_out=out_)
R={}
todo=[k for k,v in V.PARTS.items() if v.kind in ('mech',) or k in ('nakl','legL','legR','braidL','braidR')]
for k in todo:
    R[k]=route(k);print('%-8s webs %d  web length outside hidden %.1f mm  feature area outside hidden %.1f mm2'%(k,len(R[k]['lines']),R[k]['bad'],R[k]['feat_out']),flush=True)
pickle.dump(R,open('/home/claude/mech/v5routes.pkl','wb'));pickle.dump(HB,open('/home/claude/mech/v5hiddenB.pkl','wb'))
