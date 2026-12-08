import sys,json,time,os;sys.path.insert(0,'/home/claude/mech')
os.environ.setdefault('V4HOLD',json.dumps({'head':'car','armL':'bar','armR':'bar'}))
import numpy as np
import v4sim as M
from scipy.optimize import least_squares
M.WT=dict(M.WT);M.WT['braidL']=float(os.environ.get('WB','0'));M.WT['braidR']=M.WT['braidL']
QF=os.environ.get('QFILE','/home/claude/mech/v4q.json')
KEYS=M.KEYS;q0=np.array([json.load(open(QF)).get(k,M.P0[k]) for k in KEYS],float)
FIX=set(os.environ.get('FIX','').split(',')) if os.environ.get('FIX') else set()
if not M.WT['braidL']: FIX|={k for k in KEYS if k.startswith('bL') or k.startswith('bR')}
if M.SYM: FIX|=set(M.MIRRORED)
if os.environ.get('FIXA2B')=='1': FIX|={'A2b','f2b'}
free=[i for i,k in enumerate(KEYS) if k not in FIX]
lo=[];hi=[]
for i in free:
    k=KEYS[i];v=q0[i]
    if k in ('Pbx','Pby'): lo.append(v-25);hi.append(v+25)
    elif k=='gx': lo.append(-11);hi.append(11)
    elif k=='gy': lo.append(-23.5);hi.append(-14)
    elif k in ('f1','f2','f3','sb','f2b'): lo.append(v-np.pi);hi.append(v+np.pi)
    elif k in ('A1','A2','A3'): lo.append(v*0.6);hi.append(v*1.4+0.01)
    elif k=='A2b': lo.append(-4);hi.append(4)
    elif k=='elE': lo.append(38);hi.append(49)
    elif k in ('f4','rb0'): lo.append(v-np.pi);hi.append(v+np.pi)
    elif k=='rsd': lo.append(-8);hi.append(8)
    elif k=='rRx': lo.append(-15);hi.append(15)
    elif k=='e3': lo.append(3);hi.append(16)
    else: lo.append(v-25);hi.append(v+25)
lo=np.array(lo);hi=np.array(hi);x0=np.clip(q0[free],lo+1e-6,hi-1e-6)
PIVK={'armL':('armL_a',40),'armR':('armR_a',40),'head':('head_h',45),'legL':('legL_b',40),'legR':('legR_b',40),'fistL':('elL_f',40),'fistR':('elR_f',40),'braidL':('brL_b',40),'braidR':('brR_b',40)}
def extra(q,out,ex):
    p=M.mirror_pairs(dict(zip(KEYS,q)));r=[]
    for c,(pk,lim) in PIVK.items():
        k=M.PREF[c];r.append(2*max(0,np.hypot(p[k+'Qx']-M.PIN[pk][0],p[k+'Qy']-M.PIN[pk][1])-lim))
    # slots in the bar mast must stay near its axis (|x - mean P.x| <= 25)
    for c in ('head','armL','armR'):
        if M.HOLD[c]!='bar': continue
        k=M.PREF[c];Qw=np.array([M.to_world(out[c][i],[p[k+'Qx'],p[k+'Qy']]) for i in range(M.N)]);xb=Qw[:,0]-ex['P'][:,0]
        r.append(2*max(0,np.abs(xb-ex['P'][:,0].mean()*0).max()-25))
    for c in M.PREF: r.append(1*max(0,p[M.PREF[c]+'L']-110))
    return np.array(r)
def F(x):
    q=q0.copy();q[free]=x;out,ex=M.simulate(q);e,rep=M.errors(out,ex,q);return np.r_[e,extra(q,out,ex)]
t0=time.time();sol=least_squares(F,x0,bounds=(lo,hi),max_nfev=int(sys.argv[1]),x_scale='jac');print('time',round(time.time()-t0))
q=q0.copy();q[free]=sol.x;out,ex=M.simulate(q);e,rep=M.errors(out,ex,q)
print('  '.join('%s %.2f/%.2f'%(k,*v) for k,v in rep.items()));print({k:round(v,2) for k,v in M.angrep(out).items()})
print('slot travel (mm), radius:',{c:(round(a,1),round(b,1)) for c,(a,b) in M.travel(out,ex,q).items()})
json.dump({k:float(v) for k,v in M.mirror_pairs(dict(zip(KEYS,q))).items()},open(QF,'w'),indent=1)
