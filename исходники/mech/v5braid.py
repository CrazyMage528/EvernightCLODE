import sys,json,os;sys.path.insert(0,'/home/claude/mech')
import numpy as np
from scipy.optimize import least_squares
import v5sim as M
from load import D,N,t,world
rot=M.rot;tw=M.to_world;PIN=M.PIN
P=json.load(open(M.QF));O=np.array([0.0,P['gy']]);Px=P['x0']+P['A1']*np.cos(t+P['f1'])
HEAD=D['head']
def rod(x):
    e3,f4,gdx,gdy,rsd,rb0=x[:6];K3=O[None]+e3*np.c_[np.cos(t+f4),np.sin(t+f4)];Gd=np.c_[Px+gdx,np.full(N,gdy)];v=Gd-K3;nk=np.linalg.norm(v,axis=1)
    psi=np.arctan2(v[:,1],v[:,0])-rb0+np.arcsin(np.clip(rsd/nk,-1,1));return K3,Gd,psi,nk
def sim(x):
    K3,Gd,psi,nk=rod(x);M.V.TR.clear();M.V.VIOL[0]=0;pose={}
    for j,(c,ph,pb) in enumerate((('braidL','brL_h','brL_b'),('braidR','brR_h','brR_b'))):
        k=6+5*j;Qb=x[k:k+2];Gb=x[k+2:k+4];Lb=x[k+4];a=np.zeros((N,3))
        for i in range(N): a[i],_=M.solve_link(tw(HEAD[i],PIN[ph]),PIN[pb],Qb,tw(np.r_[K3[i],np.degrees(psi[i])],Gb),Lb,world(c,Qb)[i])
        pose[c]=a
    return pose,K3,Gd,psi,nk,np.array(M.V.TR),M.V.VIOL[0]
def conc(x,pose,K3,Gd,psi):
    r=[];idx=np.linspace(0,N-1,6).astype(int)
    for j,c in enumerate(('braidL','braidR')):
        k=6+5*j;Qb=x[k:k+2];Qw=np.array([tw(pose[c][i],Qb) for i in range(N)]);fr=[np.r_[K3[i],np.degrees(psi[i])] for i in range(N)]
        L_=np.array([rot(-psi[i])@(Qw[i]-K3[i]) for i in range(N)]);s=L_[np.argsort(L_[:,0])][idx]
        r.append(np.maximum(0,np.array([M.sd4('BRAIDS',i,Qw[i])[0] for i in range(0,N,2)])+3.5))
        r+=[np.maximum(0,M.sd4('ALL',i,np.array([tw(fr[i],s_) for s_ in s]))+3.5) for i in range(0,N,3)]
        # the rod's fork arm from the guide region to the slot
        r+=[np.maximum(0,M.sd4('ALL',i,np.array([Gd[i]+(tw(fr[i],x[k+2:k+4]*0)+(Qw[i]-Gd[i])*s_)-Gd[i] for s_ in (0.3,0.6)]))+3.5) for i in range(0,N,3)]
    r+=[np.maximum(0,M.sd4('ALL',i,np.array([K3[i]+(Gd[i]-K3[i])*s_ for s_ in (0.2,0.4,0.6,0.8,1.0)]))+3.5) for i in range(0,N,3)]
    return np.concatenate(r)
def res(x):
    pose,K3,Gd,psi,nk,tr,vi=sim(x);r=[((pose[c][:,2]-D[c][:,2]+180)%360-180) for c in pose]
    r+=[25*np.maximum(0,0.40-tr),[10*vi,20*max(0,4-x[0]),3*max(0,x[0]-15),5*max(0,40-nk.min()),20*max(0,np.abs(x[4])/nk.min()-0.5)]]
    r+=[[3*max(0,np.linalg.norm(x[6:8]-PIN['brL_b'])-30),3*max(0,np.linalg.norm(x[11:13]-PIN['brR_b'])-30),20*max(0,10-x[10]),20*max(0,10-x[15])]]
    r.append(3*conc(x,pose,K3,Gd,psi));return np.concatenate([np.ravel(z) for z in r])
seed=int(sys.argv[1]);ntr=int(sys.argv[2]);rng=np.random.default_rng(seed);best=None
for trial in range(ntr):
    x0=np.r_[rng.uniform(5,13),rng.uniform(-np.pi,np.pi),rng.uniform(-5,5),rng.uniform(40,90),rng.uniform(-3,3),rng.uniform(-0.3,0.3),
             PIN['brL_b']+rng.uniform(-25,25,2),rng.uniform(-40,40,2),rng.uniform(12,45),PIN['brR_b']+rng.uniform(-25,25,2),rng.uniform(-40,40,2),rng.uniform(12,45)]
    try: s=least_squares(res,x0,max_nfev=150)
    except Exception: continue
    pose,K3,Gd,psi,nk,tr,vi=sim(s.x);e=max(np.abs((pose[c][:,2]-D[c][:,2]+180)%360-180).max() for c in pose);cm=conc(s.x,pose,K3,Gd,psi).max()
    print('trial',trial,'braid err %.2f conc %.2f tmin %.2f e3 %.1f rodlen %.0f'%(e,cm,tr.min(),s.x[0],nk.mean()),flush=True)
    if tr.min()<0.38 or vi>0.01 or s.x[0]<3.9: continue
    if best is None or e+2*cm<best[0]:
        best=(e+2*cm,s.x);json.dump({'err':e,'conc':float(cm),'x':s.x.tolist()},open('/home/claude/mech/v5braid_%d.json'%seed,'w'))
