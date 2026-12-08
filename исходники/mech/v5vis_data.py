# visibility clauses: every point of non-art material must be hidden behind some art (or the box front / the panel) that lies in front of it
import sys,os,pickle;sys.path.insert(0,'/home/claude/mech')
import numpy as np,v5parts as V
from shapely.geometry import Point
from shapely.prepared import prep
from shapely import affinity
N=V.N;FR=range(0,N,2)
ARTP={'torso':'torso','head':'head','collar':'collar','lens':'lens','nakl':'nakl','fistL':'fistL','fistR':'fistR','legL':'legL','legR':'legR','braidL':'braidL','braidR':'braidR'}
def artw(k,i): return V.wgeom(V.ART[k],V.POSE[V.PARTS[k].body][i])
COV={i:[(k,prep(artw(k,i))) for k in ARTP]+[('boxfront',prep(V.PARTS['boxfront'].shape)),('panel',prep(V.PARTS['panel'].shape))] for i in FR}
def samples(k,step=1.5):
    pt=V.PARTS[k];g=pt.shape
    if pt.kind=='art': g=g.difference(V.ART[k].buffer(0.3))
    if g.is_empty or g.area<0.5: return np.zeros((0,2))
    x0,y0,x1,y1=g.bounds;xs,ys=np.meshgrid(np.arange(x0,x1,step),np.arange(y0,y1,step));P=np.c_[xs.ravel(),ys.ravel()]
    pg=prep(g.buffer(-0.3));P=P[[pg.contains(Point(*q)) for q in P]]
    # plus boundary points
    for gg in getattr(g,'geoms',[g]):
        r=gg.exterior;P=np.r_[P,np.array([r.interpolate(s).coords[0] for s in np.arange(0,r.length,step)])]
    return P
CL={};EXPO={}
for k,pt in V.PARTS.items():
    if pt.kind=='fixed' or k=='collar': continue
    S=samples(k);sets={};ex=[]
    for i in FR:
        P_=V.POSE[pt.body][i];Wp=P_[:2]+S@V.rot(np.radians(P_[2])).T
        for q in Wp:
            pq=Point(*q);c=frozenset(n for n,g in COV[i] if n!=k and g.contains(pq))
            if not c: ex.append((i,tuple(np.round(q,1))))
            else: sets[c]=sets.get(c,0)+1
    # keep minimal sets only (a superset clause is implied by its subset)
    mins=[s for s in sets if not any(o<s for o in sets)]
    CL[k]=mins;EXPO[k]=ex
    print('%-9s samples %5d  clauses %3d  exposed %d'%(k,len(S),len(mins),len(ex)),flush=True)
pickle.dump(dict(CL=CL,EXPO=EXPO),open('/home/claude/mech/v5vis_data.pkl','wb'))
