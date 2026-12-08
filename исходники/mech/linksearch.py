import sys;sys.path.insert(0,'/home/claude/mech');from bodies import *
from scipy.optimize import minimize
LOW={'world','HS','VS'}
def cost(q,A,B):
    a=q[:2];b=q[2:];PA=world(A,a);PB=world(B,b);d=np.linalg.norm(PA-PB,axis=1)
    pen=sum(max(0,abs(v)-70)**2 for v in q)*0.01+max(0,8-d.mean())**2
    if B in LOW: pen+=max(0,PB[:,1].max()-28)**2
    if A=='J': pen+=a@a  # J is a point: force a=0
    return d.std()+pen
def search(A,B,n=30,seed=0):
    rng=np.random.default_rng(seed);res=[]
    for k in range(n):
        q0=rng.uniform(-50,50,4);q0[3]=rng.uniform(-60,20) if B in LOW else q0[3]
        if A=='J': q0[:2]=0
        r=minimize(cost,q0,args=(A,B),method='Nelder-Mead',options=dict(maxiter=2500,xatol=1e-3,fatol=1e-6));res.append((r.fun,r.x))
    res.sort(key=lambda z:z[0]);out=[]
    for f,x in res:
        if all(np.linalg.norm(x-y)>8 for _,y in out): out.append((f,x))
        if len(out)>=2: break
    return out
for pair in sys.argv[1:]:
    A,B=pair.split('-')
    for f,x in search(A,B):
        d=np.linalg.norm(world(A,x[:2])-world(B,x[2:]),axis=1)
        print('%s-%s std %.3f  %s%s %s%s L=%.1f'%(A,B,f,A,x[:2].round(1),B,x[2:].round(1),d.mean()),flush=True)
