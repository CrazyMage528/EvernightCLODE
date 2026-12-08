import sys,json,os;sys.path.insert(0,'/home/claude/mech')
import numpy as np,v4sim as M
from scipy.optimize import least_squares
QF='/home/claude/mech/v4q.json';P=json.load(open(QF));KEYS=M.KEYS
FREE=[k for k in sys.argv[1].split(',')];seed=int(sys.argv[2]);ntr=int(sys.argv[3])
q0=np.array([P.get(k,M.P0[k]) for k in KEYS],float);fi=[KEYS.index(k) for k in FREE]
def F(x):
    q=q0.copy();q[fi]=x;out,ex=M.simulate(q);e,rep=M.errors(out,ex,q);return e
def score(x):
    q=q0.copy();q[fi]=x;out,ex=M.simulate(q);e,rep=M.errors(out,ex,q)
    errmax=max(rep[b][1] for b in ('torso','head','fistL','fistR','braidL','braidR','legL','legR','armL','armR'));return errmax,rep['conceal'][1],rep['tmin'][0],(e**2).sum()
rng=np.random.default_rng(seed);best=(score(q0[fi]),q0[fi].copy());print('start',best[0],flush=True)
for tr in range(ntr):
    x0=q0[fi].copy()
    if tr>0: x0=x0+rng.normal(0,8,len(x0))
    try: s=least_squares(F,x0,max_nfev=80)
    except Exception: continue
    sc=score(s.x)
    if sc[2]>=0.38 and sc[3]<best[0][3]: best=(sc,s.x.copy());print('trial',tr,'errmax %.2f conceal max %.2f tmin %.2f cost %.0f'%sc,flush=True)
q=q0.copy();q[fi]=best[1];P2=dict(P);P2.update({k:float(v) for k,v in zip(KEYS,q)})
json.dump(P2,open('/home/claude/mech/localfit_%s_%d.json'%(sys.argv[1].replace(',','_')[:20],seed),'w'),indent=1);print('done',best[0])
