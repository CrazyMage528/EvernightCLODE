import sys,json,os,numpy as np
from scipy.optimize import least_squares
import v4sim as M
from load import D,N,t,world
rot=M.rot;tw=M.to_world;PIN=M.PIN
P=json.load(open('/home/claude/mech/v4q.json'));q=np.array([P.get(k,M.P0[k]) for k in M.KEYS]);OUT,EX=M.simulate(q)
TOR=OUT['torso'];HOLDH=os.environ.get('HH','bar');BAR=[np.r_[EX['P'][i][0],0,0] if HOLDH=='bar' else np.r_[EX['P'][i],0] for i in range(N)]
CWH=float(os.environ.get('CWH','5'))
K=PIN['head_h'];MS=3.5;MP=3.5
def sim(x):
    Qb=x[:2];G=x[2:4];L=x[4];M.V.TR.clear();M.V.VIOL[0]=0;H=np.zeros((N,3))
    for i in range(N):
        piv=tw(TOR[i],PIN['head_t']);H[i],_=M.solve_link(piv,K,Qb,tw(BAR[i],G),L,world('head',Qb)[i])
    return H,np.array(M.V.TR),M.V.VIOL[0]
def conc(x,H):
    Qb=x[:2];Qw=np.array([tw(H[i],Qb) for i in range(N)]);Ql=np.array([Qw[i]-BAR[i][:2] for i in range(N)])
    idx=np.linspace(0,N-1,7).astype(int);s=Ql[np.argsort(Ql[:,1])][idx]
    a=[np.maximum(0,np.array([M.front_sd(i,Qw[i:i+1])[0] for i in range(N)])+MP)]
    a+=[np.maximum(0,M.back_sd(i,np.array([BAR[i][:2]+s_ for s_ in s]))+MS) for i in range(N)]
    return np.concatenate(a)
def err(H):
    e=[np.array([tw(H[i],pt) for i in range(N)])-world('head',np.array(pt,float)) for pt in M.EV['head']];return np.concatenate([x.ravel() for x in e])
def res(x):
    H,tr,vi=sim(x);return np.r_[err(H),15*np.maximum(0,0.42-tr),10*vi,CWH*conc(x,H),2*max(0,10-x[4])]
rows=[]
for dx in np.arange(-30,31,3.0):
    for dy in np.arange(-25,46,3.0):
        Qb=K+np.array([dx,dy]);W=world('head',Qb);Pl=np.array([W[i]-BAR[i][:2] for i in range(N)])
        x_,y_=Pl[:,0],Pl[:,1];A=np.c_[2*x_,2*y_,np.ones(N)];s=np.linalg.lstsq(A,x_*x_+y_*y_,rcond=None)[0];G=s[:2];L=np.sqrt(max(s[2]+G@G,1e-6))
        if L>110: m=Pl.mean(0);u,sv,vt=np.linalg.svd(Pl-m);G=m+vt[1]*110;L=110.0
        r=np.abs(np.linalg.norm(Pl-G,axis=1)-L).max()/np.hypot(dx,dy)
        cv=max(M.back_sd(i,np.array([BAR[i][:2]+Pl[j] for j in range(0,N,4)])).max() for i in range(0,N,2))
        rows.append((r+0.05*max(0,cv+MS),Qb,G,L))
rows.sort(key=lambda z:z[0]);best=None
seen=[]
for z in rows[:40]:
    if any(np.linalg.norm(z[1]-s_)<6 for s_ in seen): continue
    seen.append(z[1])
    if len(seen)>12: break
    try: sol=least_squares(res,np.r_[z[1],z[2],z[3]],max_nfev=80)
    except Exception: continue
    H,tr,vi=sim(sol.x);c=conc(sol.x,H);e=np.linalg.norm(err(H).reshape(-1,2),axis=1).max();ang=np.abs((H[:,2]-D['head'][:,2]+180)%360-180).max()
    print('cand Q %s err %.2f mm ang %.2f conc max %.2f tmin %.2f'%(sol.x[:2].round(1),e,ang,c.max(),tr.min()),flush=True)
    if tr.min()>=0.38 and vi<0.01 and (best is None or e+3*c.max()<best[0]): best=(e+3*c.max(),sol.x)
print('HOLDER',HOLDH);P.update(hQx=best[1][0],hQy=best[1][1],hGx=best[1][2],hGy=best[1][3],hL=best[1][4]);json.dump(P,open('/home/claude/mech/v4q_head2_%s_%g.json'%(HOLDH,CWH),'w'),indent=1);print('BEST',best)
