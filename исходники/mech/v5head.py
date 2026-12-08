import sys,json,os;sys.path.insert(0,'/home/claude/mech')
import numpy as np
from scipy.optimize import least_squares
import v5sim as M
from load import D,N,t,world
rot=M.rot;tw=M.to_world;PIN=M.PIN
P=json.load(open(M.QF));q=np.array([P[k] for k in M.KEYS]);OUT,EX=M.simulate(q)
K=PIN['head_h']
def build(x):
    qx,qy,sx,sa=x;Qb=K+np.array([qx,qy])
    # straight slot in the carriage: line through (sx, ys) with direction angle sa (from vertical); emulate with a 150 mm arc
    Qc=np.array([tw(OUT['torso'][i],PIN['head_t'])-EX['P'][i] for i in range(N)]).mean(0)+np.array([0,qy])   # approx pin position in the car frame
    d=np.array([np.sin(sa),np.cos(sa)]);n=np.array([d[1],-d[0]]);G=np.array([sx,Qc[1]])+n*150
    return Qb,G,150.0
def sim(x):
    Qb,G,L=build(x);a=np.zeros((N,3));M.V.TR.clear();M.V.VIOL[0]=0
    for i in range(N):
        pv=tw(OUT['torso'][i],PIN['head_t']);a[i],_=M.solve_link(pv,K,Qb,tw(np.r_[EX['P'][i],0],G),L,world('head',Qb)[i])
    return a,np.array(M.V.TR),M.V.VIOL[0]
def res(x):
    a,tr,vi=sim(x);e=[np.array([tw(a[i],pt) for i in range(N)])-world('head',np.array(pt,float)) for pt in M.EV['head']]
    Qb,G,L=build(x);out=dict(OUT);out['head']=a;pp=dict(P);pp.update(hQx=Qb[0],hQy=Qb[1],hGx=G[0],hGy=G[1],hL=L)
    pin,samp,fr,pg,gg,L_=M.feature_paths('head',out,EX,pp)
    c=[np.maximum(0,np.array([M.sd4(pg,i,pin[i])[0] for i in range(0,N,2)])+3.5)]+[np.maximum(0,M.sd4(gg,i,np.array([tw(fr[i],s) for s in samp]))+3.5) for i in range(0,N,3)]
    return np.r_[np.concatenate([z.ravel() for z in e]),15*np.maximum(0,0.5-tr),10*vi,3*np.concatenate(c)]
best=None
for qy in (10,15,20,25,30):
    for sa in (-0.3,0,0.3):
        x0=np.array([0.0,qy,np.mean([tw(OUT['torso'][i],PIN['head_t'])[0]-EX['P'][i][0] for i in range(N)]),sa])
        s=least_squares(res,x0,max_nfev=100);a,tr,vi=sim(s.x)
        e=max(np.linalg.norm(np.array([tw(a[i],pt) for i in range(N)])-world('head',np.array(pt,float)),axis=1).max() for pt in M.EV['head'])
        ang=np.abs((a[:,2]-D['head'][:,2]+180)%360-180).max();r=res(s.x);cm=r[-(len(r)-108-N-1):].max() if False else 0
        print('qy0 %d sa0 %.1f -> qx %.1f qy %.1f sx %.1f sa %.2f | err %.2f mm ang %.2f tmin %.2f'%(qy,sa,*s.x,e,ang,tr.min()),flush=True)
        if tr.min()>=0.45 and (best is None or e<best[0]): best=(e,s.x)
Qb,G,L=build(best[1]);P2=json.load(open(M.QF));P2.update(hQx=float(Qb[0]),hQy=float(Qb[1]),hGx=float(G[0]),hGy=float(G[1]),hL=L);json.dump(P2,open(M.QF,'w'),indent=1)
print('BEST',best)
