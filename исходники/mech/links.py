import sys;sys.path.insert(0,'.');from load import *
from scipy.optimize import minimize
def cost(q,A,B,box=80):
    a=q[:2];b=q[2:];PA=world(A,a);PB=world(B,b);d=np.linalg.norm(PA-PB,axis=1)
    pen=sum(max(0,abs(v)-box)**2 for v in q)*0.01+max(0,8-d.mean())**2
    return d.std()+pen
def search(A,B,n=40,seed=0):
    rng=np.random.default_rng(seed);best=[]
    for k in range(n):
        q0=rng.uniform(-60,60,4)
        r=minimize(cost,q0,args=(A,B),method='Nelder-Mead',options=dict(maxiter=3000,xatol=1e-3,fatol=1e-6))
        best.append((r.fun,r.x))
    best.sort(key=lambda z:z[0]);out=[]
    for f,x in best:
        if all(np.linalg.norm(x-y)>8 for _,y in out): out.append((f,x))
        if len(out)>=3: break
    return out
if __name__=='__main__':
    pairs=[p.split('-') for p in sys.argv[1:]]
    for A,B in pairs:
        for f,x in search(A,B):
            d=np.linalg.norm(world(A,x[:2])-world(B,x[2:]),axis=1)
            print('%s-%s: std %.3f  %s%s  %s%s  L=%.1f'%(A,B,f,A,x[:2].round(1),B,x[2:].round(1),d.mean()))
