import sys;sys.path.insert(0,'/home/claude/mech');from load import *
from scipy.optimize import least_squares
PTS=np.array([[0,0],[-30,0],[30,0],[0,-40],[0,40],[-25,-35],[25,-35]],float)
TW=np.array([world('torso',p) for p in PTS]);A=D['torso'][:,2]
YLO,YHI,WLO,WHI=map(float,sys.argv[1:5])
def sim(q):
    Pbx,Pby,x0,A1,f1,y0,A2,f2,d,beta,c,A3,f3,yW=q
    P=np.c_[x0+A1*np.cos(t+f1),y0+A2*np.cos(2*t+f2)];W=np.c_[c+A3*np.cos(t+f3),np.full(N,yW)]
    v=W-P;nv=np.linalg.norm(v,axis=1);psi=np.arctan2(v[:,1],v[:,0]);rr=d/nv
    a=psi-beta+SG*np.arccos(np.clip(rr,-1,1))
    Pb=np.array([Pbx,Pby]);out=np.zeros((len(PTS),N,2))
    for i in range(N):
        Rm=R(np.degrees(a[i]));o=P[i]-Rm@Pb;out[:,i]=o+(Rm@PTS.T).T
    return out,np.degrees(a),np.abs(rr).max(),P,W,nv
def res(q):
    out,a,ok,P,W,nv=sim(q);return np.r_[(out-TW).ravel(),20*max(0,ok-0.8),3*np.maximum(0,20-nv)]
rng=np.random.default_rng(0);best=None
lo=[-60,-80,-30,3,-10,YLO,0.5,-10,-40,-10,-60,1,-10,WLO];hi=[60,60,30,14,10,YHI,10,10,40,10,60,12,10,WHI]
for SG in (1,-1):
  for j in range(40):
    q0=[rng.uniform(-20,20),rng.uniform(-40,0),rng.uniform(-3,3),12,rng.uniform(-3,3),(YLO+YHI)/2,4,rng.uniform(-3,3),rng.uniform(-10,10),rng.uniform(-3.2,3.2),rng.uniform(-20,20),rng.uniform(3,12),rng.uniform(-3.2,3.2),(WLO+WHI)/2]
    try: r=least_squares(res,q0,bounds=(lo,hi),max_nfev=400)
    except Exception as e: continue
    if best is None or r.cost<best[0].cost: best=(r,SG)
r,SG=best;out,a,ok,P,W,nv=sim(r.x);e=np.linalg.norm(out-TW,axis=2);ea=(a-A+180)%360-180
print('K3 torso pts rms %.2f max %.2f | angle rms %.2f max %.2f | d/|v| %.2f |v| %.1f..%.1f SG %d'%(np.sqrt((e**2).mean()),e.max(),np.sqrt((ea**2).mean()),np.abs(ea).max(),ok,nv.min(),nv.max(),SG))
print('params',np.round(r.x,2));print('P y',P[:,1].min().round(1),P[:,1].max().round(1),'W x',W[:,0].min().round(1),W[:,0].max().round(1),'y',W[0,1].round(1))
np.save('k3_%d_%d.npy'%(WLO,WHI),np.r_[r.x,SG])
