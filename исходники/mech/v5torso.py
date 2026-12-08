import sys,json,numpy as np;sys.path.insert(0,'/home/claude/mech')
from scipy.optimize import least_squares
import v5sim as M
from load import D,N,t,world
rot=M.rot;V=M.V
KT=['Pbx','Pby','x0','A1','f1','y0','A2','f2','A2b','f2b','gy','A3','f3','sd','sb']
p=dict(M.P0)
def torso(x):
    d=dict(p);d.update(zip(KT,x));Pb=np.array([d['Pbx'],d['Pby']]);O=np.array([0.0,d['gy']])
    Px=d['x0']+d['A1']*np.cos(t+d['f1']);Py=d['y0']+d['A2']*np.cos(2*t+d['f2'])+d['A2b']*np.cos(t+d['f2b']);out=np.zeros((N,3));sl=np.zeros(N);W=np.zeros((N,2))
    for i in range(N):
        P=np.array([Px[i],Py[i]]);W[i]=O+d['A3']*np.array([np.cos(t[i]+d['f3']),np.sin(t[i]+d['f3'])]);v=W[i]-P;nv=np.linalg.norm(v);rr=d['sd']/nv;sl[i]=abs(rr)
        a=np.arctan2(v[1],v[0])-d['sb']+V.SG*np.arccos(np.clip(rr,-1,1));out[i]=M.pose_from(P,Pb,a)
    return out,sl,np.c_[Px,Py],W
def res(x):
    out,sl,P,W=torso(x);d=dict(zip(KT,x))
    e=[np.array([out[i,:2]+rot(np.radians(out[i,2]))@np.array(pt) for i in range(N)])-world('torso',np.array(pt,float)) for pt in M.EV['torso']]
    r=[np.concatenate([z.ravel() for z in e]),30*np.maximum(0,sl-0.85),[3*max(0,d['A1']-16),3*max(0,d['A3']-16),5*max(0,3*abs(d['A2'])+abs(d['A2b'])-14.5),5*max(0,d['gy']+18),5*max(0,-41.5+19-d['gy'])]]
    # spine (P->K2) hidden behind the dress / box
    r.append(np.concatenate([np.maximum(0,M.sd4('TORSO',i,np.array([P[i]+(W[i]-P[i])*s for s in (0.25,0.5,0.75)]))+3.5) for i in range(0,N,3)]))
    return np.concatenate([np.ravel(z) for z in r])
x0=np.array([p[k] for k in KT],float);best=None;rng=np.random.default_rng(0)
for tr in range(12):
    xs=x0 if tr==0 else x0+np.r_[rng.normal(0,4,2),rng.normal(0,2,1),0,0,rng.normal(0,2,1),0,0,0,0,rng.normal(0,2,1),rng.normal(0,2,1),rng.normal(0,0.6,1),rng.normal(0,2,1),rng.normal(0,0.5,1)]
    s=least_squares(res,xs,max_nfev=300);out,sl,P,W=torso(s.x)
    e=np.array([np.linalg.norm(np.array([out[i,:2]+rot(np.radians(out[i,2]))@np.array(pt) for i in range(N)])-world('torso',np.array(pt,float)),axis=1).max() for pt in M.EV['torso']]).max()
    ang=np.abs((out[:,2]-D['torso'][:,2]+180)%360-180).max()
    if best is None or s.cost<best[0]: best=(s.cost,s.x,e,ang);print('trial',tr,'cost %.1f torso max %.2f mm ang %.2f slot %.2f gy %.1f A3 %.1f'%(s.cost,e,ang,sl.max(),s.x[KT.index('gy')],s.x[KT.index('A3')]),flush=True)
p.update(dict(zip(KT,map(float,best[1]))));p['gx']=0.0;json.dump(p,open('/home/claude/mech/v5q.json','w'),indent=1)
