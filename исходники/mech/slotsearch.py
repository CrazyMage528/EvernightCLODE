import sys;sys.path.insert(0,'.');from load import *;from fitgeom import *
from scipy.optimize import minimize
def crank(O,r,ph,k,sgn): return np.c_[O[0]+r*np.cos(sgn*k*t+ph),O[1]+r*np.sin(sgn*k*t+ph)]
def body_line_res(body,q,k,sgn):
    ox,oy,r,ph=q;P=crank((ox,oy),r,ph,k,sgn);L=local(body,P);m,d,res,spread=line(L);return res,spread
def search(body,k,sgn,O0s,rs):
    best=None
    for O0 in O0s:
        for r0 in rs:
            for ph0 in np.linspace(0,2*np.pi,12,endpoint=False):
                f=lambda q:body_line_res(body,q,k,sgn)[0]+ (0 if q[2]>2 else 5)
                v=f([*O0,r0,ph0])
                if best is None or v<best[0]: best=(v,[*O0,r0,ph0])
    r=minimize(lambda q:body_line_res(body,q,k,sgn)[0]+(0 if q[2]>2 else 5),best[1],method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-3,fatol=1e-5))
    return r.fun,r.x,body_line_res(body,r.x,k,sgn)
if __name__=='__main__':
    body=sys.argv[1] if len(sys.argv)>1 else 'torso'
    O0s=[(x,y) for x in (-20,0,20) for y in (-60,-40,-20,0,20)]
    for k in (1,2):
        for sgn in (1,-1):
            v,q,(res,spread)=search(body,k,sgn,O0s,(5,10,15))
            print(body,'speed %dx dir %+d: res %.3f  O(%.1f,%.1f) r %.1f ph %.0f  slot travel rms %.1f'%(k,sgn,res,q[0],q[1],q[2],np.degrees(q[3])%360,spread))
