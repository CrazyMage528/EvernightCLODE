import sys,json,os;os.environ['VARIANT']='S';sys.path.insert(0,'/home/claude/mech')
import v3sim
from v3sim import *
import gearfit
Qj=json.load(open('v3q_c6.json'));
# torso link to world: fit with carriage path from exact model
os.environ['VARIANT']='E';v3sim.VARIANT[0]='E'
q=np.array([Qj.get(k,P0[k]) for k in KEYS]);out,ex=simulate(q)
gearfit.D['CAR']=np.c_[ex['P'],np.zeros(N)]
from cfit import cfit
import cfit as CF
CF.D['CAR']=gearfit.D['CAR']
x,rms,mx,pen=cfit('torso','CAR',[0,0],'world',n=60,qmax=70,lmin=8,ymax=40)
print('torso->world rms %.2f max %.2f pen %s'%(rms,mx,np.round(pen,2)),x)
Qj.update(tBx=x[0],tBy=x[1],tGx=x[2],tGy=x[3],tL=x[4])
for k,b in (('bL','braidL'),('bR','braidR')):
    d=(D[b][:,2]-D['head'][:,2]+180)%360-180;Qj['s'+k]=float(d.mean())
json.dump(Qj,open('v3qS.json','w'),indent=1)
