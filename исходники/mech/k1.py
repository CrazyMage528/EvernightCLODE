import sys;sys.path.insert(0,'.');from load import *
from scipy.optimize import minimize,least_squares
KP=np.array([[-12.9,24.5],[-2.4,17.3],[-9.3,15.6],[-12,-30],[12,-30],[0,0]])
TGT=np.stack([world('torso',p) for p in KP],1)   # N,K,2
def rot(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
def sim_k1(q,ret=False):
    px,py,x0,ax,fx,y0,ay,fy,axb,ayb,cx,cy=q
    Pb=np.array([px,py]);Ab=np.array([axb,ayb]);C=np.array([cx,cy])
    PW=np.c_[x0+ax*np.cos(t+fx),y0+ay*np.cos(2*t+fy)]
    # rocker length from target at frame 0 fit: choose L = mean distance under target torso? use free: L from first-frame solve -> we take L as mean of |A_target - C|
    At=world('torso',Ab);L=np.linalg.norm(At-C,axis=1).mean()
    v=Ab-Pb;rv=np.linalg.norm(v);out=[];phis=[]
    for i in range(N):
        # find phi: |P + R(phi) v - C| = L ; circle intersection of circle(P,rv) and circle(C,L)
        P=PW[i];d=np.linalg.norm(C-P)
        if d>rv+L or d<abs(rv-L): return None
        a=(rv**2-L**2+d**2)/(2*d);h=np.sqrt(max(rv**2-a**2,0));e=(C-P)/d;n=np.array([-e[1],e[0]])
        cands=[P+a*e+h*n,P+a*e-h*n]
        # pick branch closest to target A
        Aw=min(cands,key=lambda z:np.linalg.norm(z-At[i]))
        phi=np.arctan2(*(Aw-P)[::-1])-np.arctan2(v[1],v[0]);phis.append(phi)
        out.append(P+(rot(phi)@(KP-Pb).T).T)
    return np.array(out) if not ret else (np.array(out),np.degrees(np.unwrap(phis)))
def res(q):
    o=sim_k1(q)
    if o is None: return np.full(N*len(KP)*2,50.)
    return (o-TGT).ravel()
if __name__=='__main__':
    rng=np.random.default_rng(1);best=None
    # init from torso ref point purity analysis
    for trial in range(80):
        px,py=rng.uniform(-20,20),rng.uniform(-80,10)
        P=world('torso',np.array([px,py]));Fx=np.fft.rfft(P[:,0])/N*2;Fy=np.fft.rfft(P[:,1])/N*2
        q0=[px,py,P[:,0].mean(),abs(Fx[1]),np.angle(Fx[1]),P[:,1].mean(),abs(Fy[2]),np.angle(Fy[2]),-3.95+rng.normal(0,3),-34.3+rng.normal(0,3),-1.16+rng.normal(0,3),-21+rng.normal(0,3)]
        try: r=least_squares(res,q0,max_nfev=3000)
        except Exception as e: continue
        rms=np.sqrt(np.mean(r.fun**2))
        if best is None or rms<best[0]: best=(rms,r.x)
    rms,q=best;o=sim_k1(q);err=np.linalg.norm(o-TGT,axis=2)
    print('K1 rms %.3f mm, max %.2f mm'%(rms,err.max()));print('params',np.round(q,2))
    np.save('k1.npy',q)
