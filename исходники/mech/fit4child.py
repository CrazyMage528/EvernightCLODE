import sys,json,numpy as np
from scipy.optimize import least_squares
import v4sim as M
from load import D,N,t,world,local
rot=M.rot
PAR={'head':('torso','head_t','head_h'),'armL':('torso','armL_t','armL_a'),'armR':('torso','armR_t','armR_a'),'fistL':('armL','elL_a','elL_f'),'fistR':('armR','elR_a','elR_f'),
     'legL':('world','legL_w','legL_b'),'legR':('world','legR_w','legR_b'),'braidL':('head','brL_h','brL_b'),'braidR':('head','brR_h','brR_b')}
def apose(name,i):
    if name=='world': return np.zeros(3)
    if name=='rod':
        p=M.P0;W=np.array([p['gx'],p['gy']])+p['A3']*np.array([np.cos(t[i]+p['f3']),np.sin(t[i]+p['f3'])]);return np.r_[W,D['torso'][i,2]]
    if name in ('car','bar'):
        P=world('torso',np.array([M.P0['Pbx'],M.P0['Pby']]))[i];return np.r_[P,0.0] if name=='car' else np.r_[P[0],0,0]
    return D[name][i]
def tw(pose,pt): return pose[:2]+rot(np.radians(pose[2]))@np.asarray(pt)
def tl(pose,w): return rot(-np.radians(pose[2]))@(np.asarray(w)-pose[:2])
def sim_child(c,S,x):
    Pa,pp,pc=PAR[c];Qb=x[:2];Gs=x[2:4];L=x[4];ang=np.zeros(N);M.V.VIOL[0]=0;M.V.TR.clear()
    for i in range(N):
        piv=tw(apose(Pa,i),M.PIN[pp]);G=tw(apose(S,i),Gs)
        pose,_=M.solve_link(piv,M.PIN[pc],Qb,G,L,world(c,Qb)[i]);ang[i]=pose[2]
    da=(ang-D[c][:,2]+180)%360-180;return da,np.array(M.V.TR)
def fit(c,S,top=20):
    Pa,pp,pc=PAR[c];K=M.PIN[pc];rows=[]
    for dx in np.arange(-60,61,3.0):
        for dy in np.arange(-60,61,3.0):
            Qb=K+np.array([dx,dy]);r=np.hypot(dx,dy)
            if r<8: continue
            W=world(c,Qb);Pl=np.array([tl(apose(S,i),W[i]) for i in range(N)])
            x,y=Pl[:,0],Pl[:,1];A=np.c_[2*x,2*y,np.ones(N)];s=np.linalg.lstsq(A,x*x+y*y,rcond=None)[0];G=s[:2];L=np.sqrt(max(s[2]+G@G,1e-6))
            res=np.abs(np.linalg.norm(Pl-G,axis=1)-L).max()
            if L>150: continue
            rows.append((res/r,Qb,G,L))
    rows.sort(key=lambda z:z[0]);best=None
    for z in rows[:top]:
        x0=np.r_[z[1],z[2],z[3]]
        f=lambda x:np.r_[sim_child(c,S,x)[0],15*np.maximum(0,0.42-sim_child(c,S,x)[1]),2*max(0,8-x[4]),0.3*max(0,x[4]-90),0.3*max(0,np.linalg.norm(x[:2]-K)-70)]
        try: sol=least_squares(f,x0,max_nfev=60)
        except Exception: continue
        da,tr=sim_child(c,S,sol.x)
        sc=np.abs(da).max()+(100 if tr.min()<0.35 else 0)+(20 if sol.x[4]>110 else 0)
        if best is None or sc<best[0]: best=(sc,sol.x,np.abs(da).max(),tr.min())
    return best
if __name__=='__main__':
    res={}
    for spec in sys.argv[1:]:
        c,S=spec.split(':');b=fit(c,S)
        if b is None: print(c,S,'no solution');continue
        x=b[1];print('%-7s in %-6s: max angle err %.2f deg  tmin %.2f  Q %s G %s L %.1f'%(c,S,b[2],b[3],x[:2].round(1),x[2:4].round(1),x[4]),flush=True)
        res[spec]=dict(err=b[2],tmin=b[3],x=x.tolist())
    json.dump(res,open('/tmp/fit4_%d.json'%abs(hash(' '.join(sys.argv[1:]))%10000),'w'))
