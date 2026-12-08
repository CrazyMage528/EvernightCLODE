import sys,time;sys.path.insert(0,'/home/claude/mech');from init import *
import full
from scipy.optimize import least_squares
KEYS2=KEYS+['Lrock']
Ab=np.array([P['Abx'],P['Aby']]);P['Lrock']=np.linalg.norm(world('torso',Ab)-[P['Cx'],P['Cy']],axis=1).mean()
q0=np.array([P[k] for k in KEYS2],float)
import os
if os.path.exists('qfull.npy') and '--cont' in sys.argv: q0=np.load('qfull.npy')
full.KEYS=KEYS2
ANG=('fX','fY','f2','rf')
lo=[];hi=[]
for k,v in zip(KEYS2,q0):
    if k in ANG: lo.append(v-np.pi);hi.append(v+np.pi)
    elif k.startswith('a') and k in('aX','aY','a2'): lo.append(max(1,v*0.5));hi.append(v*1.6)
    elif k in('re',): lo.append(2);hi.append(12)
    else: lo.append(v-45);hi.append(v+45)
def F(q):
    out=full.simulate(q)
    if out is None: return np.full(NRES,30.)
    r,rep=full.errors(out);return r
out=full.simulate(q0);r0,rep=full.errors(out);NRES=len(r0)
t0=time.time();res=least_squares(F,q0,bounds=(lo,hi),max_nfev=int(sys.argv[1]),x_scale='jac',verbose=0)
out=full.simulate(res.x);r,rep=full.errors(out)
print('time %.0fs'%(time.time()-t0));print('  '.join('%s %.2f/%.2f'%(k,*v) for k,v in rep.items()))
for b in ('torso','head','fistL','fistR','braidL','braidR','legL','armL','armR'):
    d=(out[b][:,2]-D[b][:,2]+180)%360-180;print(' %s ang rms %.2f max %.2f'%(b,np.sqrt((d**2).mean()),np.abs(d).max()))
np.save('qfull.npy',res.x);import json;json.dump(dict(zip(KEYS2,map(float,res.x))),open('qfull.json','w'),indent=1)
