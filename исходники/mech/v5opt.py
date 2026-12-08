import sys,json,time,os;sys.path.insert(0,'/home/claude/mech')
import numpy as np
import v5sim as M
from scipy.optimize import least_squares
KEYS=M.KEYS;q0=np.array([M.P0[k] for k in KEYS],float)
FIX=set(M.MIRRORED)|{'gx'}|set(os.environ.get('FIX','').split(','))-{''}
free=[i for i,k in enumerate(KEYS) if k not in FIX]
lo=[];hi=[]
for i in free:
    k=KEYS[i];v=q0[i]
    if k in ('f1','f2','f3','sb','f2b','f4','rb0'): lo.append(v-np.pi);hi.append(v+np.pi)
    elif k=='gy': lo.append(-23.5);hi.append(-14)
    elif k in ('A1','A3','e3'): lo.append(max(v*0.6,4.0) if k=='e3' else v*0.6);hi.append(v*1.4+0.01)
    elif k=='rsd': lo.append(-8);hi.append(8)
    else: lo.append(v-20);hi.append(v+20)
lo=np.array(lo);hi=np.array(hi);x0=np.clip(q0[free],lo+1e-6,hi-1e-6)
def F(x):
    q=q0.copy();q[free]=x;out,ex=M.simulate(q);return M.errors(out,ex,q)[0]
t0=time.time();s=least_squares(F,x0,bounds=(lo,hi),max_nfev=int(sys.argv[1]),x_scale='jac');print('time',round(time.time()-t0))
q=q0.copy();q[free]=s.x;M.report(q,'after')
json.dump({k:float(v) for k,v in M.mirror(dict(zip(KEYS,q))).items()},open(M.QF,'w'),indent=1)
