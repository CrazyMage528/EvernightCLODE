import sys,json,time,os;QF=os.environ.get('QFILE','v3q.json');sys.path.insert(0,'/home/claude/mech');from v3sim import *
from scipy.optimize import least_squares
q0=np.array([P0[k] for k in KEYS],float)
if 'yW' in KEYS: q0[KEYS.index('yW')]=min(q0[KEYS.index('yW')],34.9)
q0=q0 if '--cont' not in sys.argv else np.array([json.load(open(QF)).get(k,P0[k]) for k in KEYS])
lo=[];hi=[]
for k,v in zip(KEYS,q0):
    if k in ('Pbx','Pby'): lo.append(v-25);hi.append(v+25)
    elif k=='yW': lo.append(20);hi.append(35)
    elif k=='gx': lo.append(-11);hi.append(11)
    elif k=='gy': lo.append(-19.7);hi.append(-16)
    elif k=="kE": lo.append(3.5);hi.append(11.5)
    elif k=='kL': lo.append(25);hi.append(100)
    elif k.endswith('ph') or k in ('f1','f2','f3','sb','rph'): lo.append(v-np.pi);hi.append(v+np.pi)
    elif k in ('A1','A2','A3','rA') or k.endswith('e'): lo.append(v*0.6);hi.append(v*1.4+0.01)
    else: lo.append(v-15);hi.append(v+15)
q0=np.clip(q0,np.array(lo)+1e-6,np.array(hi)-1e-6)
def F(q):
    out,ex=simulate(q);return errors(out,ex,q)[0]
t0=time.time();r=least_squares(F,q0,bounds=(lo,hi),max_nfev=int(sys.argv[1]),x_scale='jac');print('time',time.time()-t0)
out,ex=simulate(r.x);e,rep=errors(out,ex,r.x)
print('  '.join('%s %.2f/%.2f'%(k,*v) for k,v in rep.items()));print({k:round(v,2) for k,v in angrep(out).items()})
json.dump(dict(zip(KEYS,map(float,r.x))),open(QF,'w'),indent=1)
