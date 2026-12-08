import sys,json,numpy as np
from scipy.optimize import least_squares
import v4sim as M
from load import D,N,t,world
rot=M.rot
def tw(pose,pt): return pose[:2]+rot(np.radians(pose[2]))@np.asarray(pt)
p=json.load(open('/home/claude/mech/v4q.json'));O=np.array([p['gx'],p['gy']])
# head poses from the current v4 model (not author) so the fit includes head errors
q=np.array([p.get(k,M.P0[k]) for k in M.KEYS]);OUT,EX=M.simulate(q);HEAD=OUT['head']
def rock_ang(x):
    R0=x[0:2];e3,f4,sd,b0=x[2:6]
    K=O[None]+e3*np.c_[np.cos(t+f4),np.sin(t+f4)];v=K-R0;nv=np.linalg.norm(v,axis=1);rr=np.clip(sd/nv,-1,1)
    return np.arctan2(v[:,1],v[:,0])-b0+np.arcsin(rr),nv,K
def sim(x):
    psi,nv,K=rock_ang(x);M.V.TR.clear();M.V.VIOL[0]=0;ang={}
    for j,(c,ph,pb) in enumerate((('braidL','brL_h','brL_b'),('braidR','brR_h','brR_b'))):
        k=6+5*j;Qb=x[k:k+2];Gb=x[k+2:k+4];Lb=x[k+4];a=np.zeros(N)
        for i in range(N):
            piv=tw(HEAD[i],M.PIN[ph]);G=x[0:2]+rot(psi[i])@Gb
            pose,_=M.solve_link(piv,M.PIN[pb],Qb,G,Lb,world(c,Qb)[i]);a[i]=pose[2]
        ang[c]=a
    return ang,np.array(M.V.TR),M.V.VIOL[0],psi,nv
def res(x):
    ang,tr,vi,psi,nv=sim(x);r=[(ang[c]-D[c][:,2]+180)%360-180 for c in ang]
    r.append(15*np.maximum(0,0.42-tr));r.append([10*vi,3*max(0,x[2]-14.5),3*max(0,3-x[2]),2*max(0,8-x[10]),2*max(0,8-x[15])])
    r.append(3*np.maximum(0,np.abs(x[4])/nv-0.8))   # oscillating-slot transmission
    r.append([5*max(0,np.linalg.norm(x[6:8]-M.PIN['brL_b'])-40),5*max(0,np.linalg.norm(x[11:13]-M.PIN['brR_b'])-40)])
    r.append([5*max(0,abs(x[0])-15),5*max(0,x[1]-35),5*max(0,-15-x[1]),5*max(0,abs(x[4])-8),1*max(0,x[10]-120),1*max(0,x[15]-120)])
    return np.concatenate([np.ravel(z) for z in r])
seed=int(sys.argv[1]);ntr=int(sys.argv[2]);rng=np.random.default_rng(seed);best=None
for trial in range(ntr):
    x0=np.r_[rng.uniform(-12,12),rng.uniform(-12,32),rng.uniform(5,14),rng.uniform(-np.pi,np.pi),rng.uniform(-4,4),rng.uniform(-np.pi,np.pi),
             M.PIN['brL_b']+rng.uniform(-35,35,2),rng.uniform(-40,40,2),rng.uniform(10,45),
             M.PIN['brR_b']+rng.uniform(-35,35,2),rng.uniform(-40,40,2),rng.uniform(10,45)]
    try: sol=least_squares(res,x0,max_nfev=150)
    except Exception: continue
    ang,tr,vi,psi,nv=sim(sol.x);e=max(np.abs((ang[c]-D[c][:,2]+180)%360-180).max() for c in ang)
    if tr.min()<0.38 or vi>0.01 or abs(sol.x[0])>16 or abs(sol.x[4])>9 or max(sol.x[10],sol.x[15])>125: continue
    if best is None or e<best[0]: best=(e,sol.x,tr.min(),np.degrees(np.ptp(psi)));print('trial',trial,'braid max err %.2f tmin %.2f rocker swing %.0f deg'%(e,tr.min(),best[3]),flush=True);json.dump({'err':best[0],'tmin':best[2],'x':best[1].tolist()},open('/home/claude/mech/fitrock_%d.json'%seed,'w'))
if best: json.dump({'err':best[0],'x':best[1].tolist()},open('/home/claude/mech/fitrock_%d.json'%seed,'w'));print('BEST',round(best[0],2),np.round(best[1],1).tolist())
