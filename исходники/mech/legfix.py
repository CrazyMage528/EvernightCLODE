# Left-leg target: the art reference (legLg) slides sideways relative to the author's legL (my earlier art correction against thigh protrusion).
# A rigid leg can do the same with a moved pivot: fit world pivot c, local pivot p0 (in legLg frame) and per-frame angle.
import sys,json;sys.path.insert(0,'/home/claude/mech')
import numpy as np
from load import D,N
from artsil import SIL
from scipy.optimize import least_squares
def R(a): a=np.radians(a);c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
G=np.array(D['legLg']);pg=SIL['лист_нога_Л'][1]
ring=pg.exterior;pts=np.array([ring.interpolate(s).coords[0] for s in np.linspace(0,ring.length,150,endpoint=False)])
from shapely.geometry import Point
inner=[]
xs=np.linspace(*pg.bounds[0::2],12);ys=np.linspace(*pg.bounds[1::2],16)
for x in xs:
    for y in ys:
        if pg.contains(Point(x,y)): inner.append((x,y))
pts=np.r_[pts,np.array(inner)]
W=np.array([G[i,:2]+R(G[i,2])@pts.T[:, :].T.T if False else None for i in range(1)])
# weight: points that are ever in the visible band (y in [-12,6]) get weight 1, others 0.2
wy=np.array([[ (G[i,:2]+R(G[i,2])@p)[1] for i in range(N)] for p in pts])
w=np.where(((wy>-12)&(wy<6)).any(1),1.0,0.2)
def unpack(x): return x[:2],x[2:4],x[4:]
def res(x):
    c,p0,th=unpack(x);r=[]
    for i in range(N):
        pos=c-R(th[i])@p0      # pose of the legLg frame for a rigid leg pivoting at c
        r.append((w[:,None]*((pos+(R(th[i])@pts.T).T)-(G[i,:2]+(R(G[i,2])@pts.T).T))).ravel())
    r.append(0.05*(th-G[:,2]))
    return np.concatenate(r)
x0=np.r_[[-10,-41.09],[0,-6.75],G[:,2]]
s=least_squares(res,x0);c,p0,th=unpack(s.x)
err=[];prot=[]
for i in range(N):
    pos=c-R(th[i])@p0;e=np.linalg.norm((pos+(R(th[i])@pts.T).T)-(G[i,:2]+(R(G[i,2])@pts.T).T),axis=1);err.append((e*(w>0.5)).max())
print('pivot world',c.round(2),'local(legLg frame)',p0.round(2),'max band err %.2f mm'%max(err),'angle dev max %.2f'%np.abs(th-G[:,2]).max(),'author legL angle vs new: max %.2f'%np.abs(th-np.array(D['legL'])[:,2]).max())
json.dump({'c':c.tolist(),'p0':p0.tolist(),'th':th.tolist()},open('/home/claude/mech/legfix.json','w'))
