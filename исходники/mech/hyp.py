import sys;sys.path.insert(0,'.');from load import *;from fitgeom import *
from scipy.optimize import minimize
BOX=dict(ox=(-40,40),oy=(-90,30),r=(2.5,22))
def pen(q,keys):
    p=0
    for v,k in zip(q,keys):
        lo,hi=BOX[k];p+=max(0,lo-v)**2+max(0,v-hi)**2
    return p
def crank(ox,oy,r,ph,k,sgn): return np.c_[ox+r*np.cos(sgn*k*t+ph),oy+r*np.sin(sgn*k*t+ph)]
def slot_cost(q,body,k,sgn):
    ox,oy,r,ph=q;L=local(body,crank(ox,oy,r,ph,k,sgn));return line(L)[2]+pen([ox,oy,r],['ox','oy','r'])
def rod_cost(q,body,k,sgn):
    ox,oy,r,ph,bx,by=q;P=crank(ox,oy,r,ph,k,sgn);B=world(body,np.array([bx,by]));d=np.linalg.norm(P-B,axis=1)
    return d.std()+pen([ox,oy,r],['ox','oy','r'])+0.0*(abs(bx)>80)
def run(body):
    rng=np.random.default_rng(0)
    for name,cost,dim in (('slot',slot_cost,4),('rod',rod_cost,6)):
        for k in (1,2):
            for sgn in (1,-1):
                best=None
                for trial in range(60):
                    q0=[rng.uniform(-30,30),rng.uniform(-80,20),rng.uniform(3,18),rng.uniform(0,6.28)]
                    if dim==6: q0+= [rng.uniform(-50,50),rng.uniform(-80,40)]
                    r=minimize(cost,q0,args=(body,k,sgn),method='Nelder-Mead',options=dict(maxiter=3000,xatol=1e-3,fatol=1e-6))
                    if best is None or r.fun<best.fun: best=r
                q=best.x;extra=''
                if name=='rod':
                    P=crank(*q[:4],k,sgn);B=world(body,q[4:6]);extra='rod L %.1f  B body(%.1f,%.1f)'%(np.linalg.norm(P-B,axis=1).mean(),q[4],q[5])
                else:
                    L=local(body,crank(*q,k,sgn));m,dd,res,spread=line(L);extra='slot through body(%.1f,%.1f) dir(%.2f,%.2f) travel±%.1f'%(m[0],m[1],dd[0],dd[1],spread*1.41)
                print('%s %s %dx dir%+d: cost %.3f O(%.1f,%.1f) r %.1f ph %.0f | %s'%(body,name,k,sgn,best.fun,q[0],q[1],q[2],np.degrees(q[3])%360,extra))
if __name__=='__main__': run(sys.argv[1] if len(sys.argv)>1 else 'torso')
