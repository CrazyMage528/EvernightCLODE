import sys,time,json;sys.path.insert(0,'/home/claude/mech');from init import *
import full
from scipy.optimize import least_squares
full.ARCH=2;full.BRL_MEM='torso'
KEYS2=KEYS+['Lrock','te','tf'];full.KEYS=KEYS2
q=json.load(open('qfull_unc.json')) if '--cont' not in sys.argv else json.load(open('qA2.json'))
if '--cont' not in sys.argv:
    # torso: B point where rocker A was; eccentric te, tf, L: init from geometry: choose B at torso(-20,-20), rod to O1 roughly horizontal
    q.update(Abx=-25.0,Aby=-25.0,te=6.0,tf=0.0,Lrock=25.0)
    q.update(bLqx=0.8,bLqy=22.4,bLgx=-52.3,bLgy=21.6,bLL=10.8)  # braidL link torso (from earlier fit)
    q.update(lGy=-30.0)
q0=np.array([q[k] for k in KEYS2],float)
ANG=('fX','fY','f2','rf','tf')
lo=[];hi=[]
for k,v in zip(KEYS2,q0):
    if k in ANG: lo.append(v-2*np.pi);hi.append(v+2*np.pi)
    elif k in('aX','aY','a2'): lo.append(1);hi.append(25)
    elif k in('re','te'): lo.append(1.5);hi.append(15)
    else: lo.append(v-60);hi.append(v+60)
def F(q):
    out=full.simulate(q)
    if out is None: return np.full(NRES,30.)
    return full.errors(out)[0]
o=full.simulate(q0)
if o is None: print('init fail');sys.exit()
NRES=len(full.errors(o)[0])
# multi-start on torso eccentric phase
best=None
for tf0 in np.linspace(0,2*np.pi,6,endpoint=False) if '--cont' not in sys.argv else [q0[KEYS2.index('tf')]]:
    qq=q0.copy();qq[KEYS2.index('tf')]=tf0
    if full.simulate(qq) is None: continue
    r=least_squares(F,qq,bounds=(lo,hi),max_nfev=int(sys.argv[1]),x_scale='jac')
    if best is None or r.cost<best.cost: best=r
out=full.simulate(best.x);r,rep=full.errors(out)
print('  '.join('%s %.2f/%.2f'%(k,*v) for k,v in rep.items()))
for b in ('torso','head','fistL','fistR','braidL','braidR','legL','armL','armR'):
    d=(out[b][:,2]-D[b][:,2]+180)%360-180;print(' %s ang rms %.2f max %.2f'%(b,np.sqrt((d**2).mean()),np.abs(d).max()))
json.dump(dict(zip(KEYS2,map(float,best.x))),open('qA2.json','w'),indent=1)
