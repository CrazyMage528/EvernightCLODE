import sys;sys.path.insert(0,'/home/claude/mech');from load import *
from scipy.optimize import least_squares
PTS=np.array([[0,0],[-30,0],[30,0],[0,-40],[0,40],[-25,-35],[25,-35]],float)
TW=np.array([world('torso',p) for p in PTS])  # (k,N,2)
A=D['torso'][:,2]
def sim(q):
    Pbx,Pby,x0,A1,f1,y0,A2,f2,r,beta,c2,A3,f3,s=q[:13].tolist()+[q[13] if len(q)>13 else 1]
    P=np.c_[x0+A1*np.cos(t+f1),y0+A2*np.cos(2*t+f2)]
    rhs=(c2+A3*np.cos(t+f3)-P[:,0])/r;ok=np.abs(rhs).max()
    a=-beta+SG*np.arccos(np.clip(rhs,-1,1))
    Pb=np.array([Pbx,Pby]);out=np.zeros((len(PTS),N,2))
    for i in range(N):
        Rm=R(np.degrees(a[i]));o=P[i]-Rm@Pb
        out[:,i]=o+(Rm@PTS.T).T
    return out,np.degrees(a),ok,P
def res(q):
    out,a,ok,P=sim(q);return np.r_[(out-TW).ravel(),20*max(0,ok-0.9)]
SG=1;YM=float(sys.argv[2]);YLO=float(sys.argv[3])
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 0);best=None
k1=np.load('k1b_20.npy')
for SG in (1,-1):
  for j in range(40):
    Pb=k1[:2]+rng.uniform(-15,15,2)
    q0=[*Pb,rng.uniform(-3,3),11,rng.uniform(-3,3),7,4,rng.uniform(-3,3),rng.uniform(25,60),rng.uniform(-3.2,3.2),rng.uniform(-20,20),rng.uniform(3,12),rng.uniform(-3.2,3.2)]
    lo=[-60,-80,-30,3,-10,YLO,0.5,-10,12,-7,-80,1,-10];hi=[60,60,30,20,10,YM,10,10,70,7,80,15,10]
    try: r=least_squares(res,q0,bounds=(lo,hi),max_nfev=400)
    except Exception as e: continue
    if best is None or r.cost<best[0].cost: best=(r,SG)
r,SG=best;out,a,ok,P=sim(r.x);e=np.linalg.norm(out-TW,axis=2);ea=(a-A+180)%360-180
print('K2 torso pts rms %.2f max %.2f | angle rms %.2f max %.2f | ratio %.2f SG %d'%(np.sqrt((e**2).mean()),e.max(),np.sqrt((ea**2).mean()),np.abs(ea).max(),ok,SG))
print('params',np.round(r.x,2))
B=np.r_[r.x[0]+r.x[8]*np.cos(r.x[9]),r.x[1]+r.x[8]*np.sin(r.x[9])];print('B torso frame',B.round(1),'P world y range',P[:,1].min().round(1),P[:,1].max().round(1))
np.save('k2_%d.npy'%YM,np.r_[r.x,SG])
