import sys,json,numpy as np
from scipy.optimize import least_squares
import v4sim as M
from load import D,N,t,world
rot=M.rot;ci=M.ci
def tw(pose,pt): return pose[:2]+rot(np.radians(pose[2]))@np.asarray(pt)
p=M.P0
ROD=np.array([np.r_[np.array([p['gx'],p['gy']])+p['A3']*np.array([np.cos(t[i]+p['f3']),np.sin(t[i]+p['f3'])]),D['torso'][i,2]] for i in range(N)])
YH=sys.argv[1] if len(sys.argv)>1 else 'torso'   # yoke pivot body
def par(name,i): return D[name][i] if name!='rod' else ROD[i]
def sim(x):
    Yp=x[0:2];Qr=x[2:4];Gy=x[4:6];Ly=x[6];M.V.TR.clear();M.V.VIOL[0]=0
    yaw=np.zeros(N);ang={'braidL':np.zeros(N),'braidR':np.zeros(N)}
    for i in range(N):
        Yw=tw(par(YH,i),Yp);Rw=tw(ROD[i],Qr)
        # yoke: pivot Yw, slot centre Gy (yoke frame) at distance |Gy| from pivot, rod pin at distance Ly from slot centre
        ref=Yw+rot(np.radians(yaw[i-1] if i else D['torso'][i,2]))@Gy
        Gw=ci(Yw,np.linalg.norm(Gy),Rw,Ly,ref);a=np.arctan2(*(Gw-Yw)[::-1])-np.arctan2(Gy[1],Gy[0]);yaw[i]=np.degrees(a)
        Ypose=np.r_[Yw-rot(a)@Yp*0,np.degrees(a)];Ypose[:2]=Yw
        for j,(c,ph,pb) in enumerate((('braidL','brL_h','brL_b'),('braidR','brR_h','brR_b'))):
            k=7+5*j;Qb=x[k:k+2];Gb=x[k+2:k+4];Lb=x[k+4]
            piv=tw(D['head'][i],M.PIN[ph]);G=tw(Ypose,Gb)
            pose,_=M.solve_link(piv,M.PIN[pb],Qb,G,Lb,world(c,Qb)[i]);ang[c][i]=pose[2]
    return ang,np.array(M.V.TR),M.V.VIOL[0]
def res(x):
    ang,tr,vi=sim(x);r=[]
    for c in ang: r.append((ang[c]-D[c][:,2]+180)%360-180)
    r.append(15*np.maximum(0,0.42-tr));r.append([10*vi]);r.append([2*max(0,8-x[6]),2*max(0,8-x[11]),2*max(0,8-x[16])])
    return np.concatenate(r)
rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 0);best=None
for trial in range(int(sys.argv[3]) if len(sys.argv)>3 else 40):
    x0=np.r_[rng.uniform(-20,20),rng.uniform(20,60),rng.uniform(-10,10),rng.uniform(20,70),rng.uniform(-25,25),rng.uniform(-25,25),rng.uniform(10,40),
             rng.uniform(-10,40),rng.uniform(0,60),rng.uniform(-40,40),rng.uniform(-10,50),rng.uniform(10,50),
             rng.uniform(-40,10),rng.uniform(0,60),rng.uniform(-40,40),rng.uniform(-10,50),rng.uniform(10,50)]
    try: sol=least_squares(res,x0,max_nfev=120)
    except Exception: continue
    ang,tr,vi=sim(sol.x);e=max(np.abs((ang[c]-D[c][:,2]+180)%360-180).max() for c in ang)
    if tr.min()<0.35 or vi>0.01: continue
    if best is None or e<best[0]: best=(e,sol.x,tr.min());print('trial',trial,'max braid err %.2f tmin %.2f'%(e,tr.min()),flush=True)
if best: print('BEST',YH,round(best[0],2),np.round(best[1],1).tolist());json.dump({'yh':YH,'err':best[0],'x':best[1].tolist()},open('/home/claude/mech/fitbraid_%s.json'%YH,'w'))
