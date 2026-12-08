import sys,json,os,numpy as np
from scipy.optimize import least_squares
os.environ.setdefault('SYM','1');os.environ.setdefault('SYMSET','l,f')
import v4sim as M
from load import D,N,t,world
rot=M.rot;tw=M.to_world;PIN=M.PIN
P=json.load(open('/home/claude/mech/v4q.json'))
q=np.array([P.get(k,M.P0[k]) for k in M.KEYS]);OUT,EX=M.simulate(q);HEAD=OUT['head'];O=np.array([P['gx'],P['gy']])
MP,MS,MB=3.5,3.5,3.5
def rock(x):
    R0=x[0:2];e3,f4,sd,b0=x[2:6];K=O[None]+e3*np.c_[np.cos(t+f4),np.sin(t+f4)];v=K-R0;nv=np.linalg.norm(v,axis=1)
    return np.arctan2(v[:,1],v[:,0])-b0+np.arcsin(np.clip(sd/nv,-1,1)),nv,K
def sim(x):
    psi,nv,K=rock(x);M.V.TR.clear();M.V.VIOL[0]=0;ang={};pose={}
    for j,(c,ph,pb) in enumerate((('braidL','brL_h','brL_b'),('braidR','brR_h','brR_b'))):
        k=6+5*j;Qb=x[k:k+2];Gb=x[k+2:k+4];Lb=x[k+4];a=np.zeros((N,3))
        for i in range(N):
            piv=tw(HEAD[i],PIN[ph]);G=x[0:2]+rot(psi[i])@Gb
            a[i],_=M.solve_link(piv,PIN[pb],Qb,G,Lb,world(c,Qb)[i])
        pose[c]=a
    return pose,psi,K,np.array(M.V.TR),M.V.VIOL[0],nv
def conc(x,pose,psi,K):
    R0=x[0:2];out=[];idx=np.linspace(0,N-1,5).astype(int)
    for j,c in enumerate(('braidL','braidR')):
        k=6+5*j;Qb=x[k:k+2];Gb=x[k+2:k+4]
        Qw=np.array([tw(pose[c][i],Qb) for i in range(N)]);Gw=np.array([R0+rot(psi[i])@Gb for i in range(N)])
        rp=[np.r_[R0,np.degrees(psi[i])] for i in range(N)]
        Ql=np.array([rot(-psi[i])@(Qw[i]-R0) for i in range(N)]);sA=Ql[np.argsort(Ql[:,0])][idx]
        pA=[np.maximum(0,np.array([M.front_sd(i,Qw[i:i+1])[0] for i in range(0,N,2)])+MP)]+[np.maximum(0,M.back_sd(i,np.array([tw(rp[i],s) for s in sA]))+MS) for i in range(0,N,3)]
        pA+=[np.maximum(0,M.back_sd(i,np.array([R0+(Qw[i]-R0)*s for s in (0.3,0.6,0.85)]))+MB) for i in range(0,N,3)]
        Gl=np.array([rot(-np.radians(pose[c][i][2]))@(Gw[i]-pose[c][i][:2]) for i in range(N)]);sB=Gl[np.argsort(Gl[:,0])][idx]
        pB=[np.maximum(0,np.array([M.front_sd(i,Gw[i:i+1])[0] for i in range(0,N,2)])+MP)]+[np.maximum(0,M.front_sd(i,np.array([tw(pose[c][i],s) for s in sB]))+MS) for i in range(0,N,3)]
        pB+=[np.maximum(0,M.back_sd(i,np.array([R0+(Gw[i]-R0)*s for s in (0.3,0.6,0.85)]))+MB) for i in range(0,N,3)]
        pA=np.concatenate(pA);pB=np.concatenate(pB);out.append(pA if (pA**2).sum()<=(pB**2).sum() else pB)
    out.append(np.concatenate([np.maximum(0,M.back_sd(i,np.array([R0+(K[i]-R0)*s for s in (0.3,0.6)]))+MB) for i in range(0,N,3)]))
    return np.concatenate(out)
CWB=float(os.environ.get('CWB','3'))
def res(x):
    pose,psi,K,tr,vi,nv=sim(x);r=[((pose[c][:,2]-D[c][:,2]+180)%360-180) for c in pose]
    r.append(15*np.maximum(0,0.42-tr));r.append([10*vi,3*max(0,x[2]-15),3*max(0,3-x[2]),2*max(0,10-x[10]),2*max(0,10-x[15]),3*max(0,abs(x[0])-15)])
    r.append(5*np.maximum(0,np.abs(x[4])/nv-0.8))
    r.append([3*max(0,np.linalg.norm(x[6:8]-PIN['brL_b'])-28),3*max(0,np.linalg.norm(x[11:13]-PIN['brR_b'])-28)])
    r.append(CWB*conc(x,pose,psi,K));return np.concatenate([np.ravel(z) for z in r])
seed=int(sys.argv[1]);ntr=int(sys.argv[2]);rng=np.random.default_rng(seed);best=None
x_cur=np.r_[P['rRx'],P['rRy'],P['e3'],P['f4'],P['rsd'],P['rb0'],P['bLQx'],P['bLQy'],P['bLGx'],P['bLGy'],P['bLL'],P['bRQx'],P['bRQy'],P['bRGx'],P['bRGy'],P['bRL']]
for trial in range(ntr):
    x0=x_cur.copy() if trial==0 and seed==0 else np.r_[rng.uniform(-12,12),rng.uniform(-10,30),rng.uniform(5,14),rng.uniform(-np.pi,np.pi),rng.uniform(-4,4),rng.uniform(-np.pi,np.pi),
             PIN['brL_b']+rng.uniform(-22,22,2),rng.uniform(-40,40,2),rng.uniform(12,45),PIN['brR_b']+rng.uniform(-22,22,2),rng.uniform(-40,40,2),rng.uniform(12,45)]
    try: sol=least_squares(res,x0,max_nfev=150)
    except Exception: continue
    pose,psi,K,tr,vi,nv=sim(sol.x);e=max(np.abs((pose[c][:,2]-D[c][:,2]+180)%360-180).max() for c in pose);cc=conc(sol.x,pose,psi,K)
    if tr.min()<0.38 or vi>0.01: continue
    sc=e+0.5*cc.max()
    if best is None or sc<best[0]:
        best=(sc,sol.x);print('trial',trial,'braid err %.2f  conceal max %.2f sum %.1f tmin %.2f'%(e,cc.max(),cc.sum(),tr.min()),flush=True)
        json.dump({'err':e,'cmax':float(cc.max()),'x':sol.x.tolist()},open('/home/claude/mech/fitbraid2_%d.json'%seed,'w'))
