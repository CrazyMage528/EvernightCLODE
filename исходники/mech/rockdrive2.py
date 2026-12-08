import sys,json;sys.path.insert(0,'/home/claude/mech');from load import *
from scipy.optimize import least_squares
q=json.load(open('v3q.json'));W=np.array([q['rWx'],q['rWy']]);psi_t=np.load('psi_target.npy')
GP={'GL':(np.array([-20.,-22.]),1),'GR':(np.array([10.,-22.]),-1)}
def rot(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
def sim(p,g):
    O,dr=GP[g];e,ph,Lr,ux,uy=p;u=np.array([ux,uy]);ru=np.linalg.norm(u);out=[];tr=[]
    for i in range(N):
        C=O+e*np.array([np.cos(t[i]+ph),dr*np.sin(t[i]+ph)]);d=np.linalg.norm(C-W)
        if d>ru+Lr or d<abs(ru-Lr): return None,None
        a=(ru**2-Lr**2+d**2)/(2*d);h=np.sqrt(max(ru*ru-a*a,0));ev=(C-W)/d;n=np.array([-ev[1],ev[0]])
        best=None
        for X in (W+a*ev+h*n,W+a*ev-h*n):
            ps=np.arctan2(X[1]-W[1],X[0]-W[0])-np.arctan2(uy,ux);ps=(ps+np.pi)%(2*np.pi)-np.pi
            if best is None or abs(ps-psi_t[i])<abs(best[0]-psi_t[i]): best=(ps,X)
        ps,X=best;out.append(ps);v1=X-W;v2=X-C;tr.append(abs(v1[0]*v2[1]-v1[1]*v2[0])/(ru*Lr))
    return np.array(out),np.array(tr)
rng=np.random.default_rng(0)
for g in ('GR','GL'):
    best=None
    for j in range(80):
        p0=[rng.uniform(3,10),rng.uniform(-3.2,3.2),rng.uniform(20,60),rng.uniform(-25,25),rng.uniform(-30,0)]
        def res(p):
            o,tr=sim(p,g)
            if o is None: return np.full(N+1,5.)
            return np.r_[np.degrees(o-psi_t),20*max(0,0.5-tr.min()),5*max(0,14-np.hypot(p[3],p[4]))]
        try: r=least_squares(res,p0,bounds=([4,-7,10,-35,-40],[11,7,90,35,20]),max_nfev=300)
        except Exception: continue
        if best is None or r.cost<best.cost: best=r
    o,tr=sim(best.x,g);e=np.degrees(o-psi_t)
    print(g,'rms %.2f max %.2f tmin %.2f'%(np.sqrt((e**2).mean()),np.abs(e).max(),tr.min()),'e %.1f ph %.2f L %.1f u(%.1f,%.1f)'%tuple(best.x))
    np.save('rock3_%s.npy'%g,best.x)
