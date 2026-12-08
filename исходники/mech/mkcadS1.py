import sys,json,os;sys.path.insert(0,'/home/claude/mech');os.environ['VARIANT']='E'
from v3sim import *
C=json.load(open('/home/claude/work/cad_E.json'))
Q=json.load(open('v3q.json'));q=np.array([Q.get(k,P0[k]) for k in KEYS]);out,ex=simulate(q)
for b,dn,ph,pb in (('braidL','braidL','brL_h','brL_b'),('braidR','braidRm','brR_h','brR_b')):
    off=((D[dn][:,2]-D['head'][:,2]+180)%360-180).mean();arr=[]
    for i in range(N):
        H=out['head'][i];piv=H[:2]+rot(np.radians(H[2]))@PIN[ph];a=np.radians(H[2]+off);arr.append([*(piv-rot(a)@PIN[pb]),float(np.degrees(a))])
    C['drv'][dn]=arr;e=(np.array(arr)[:,2]-D[dn][:,2]+180)%360-180;print(dn,'angle err max %.1f'%np.abs(e).max())
json.dump(C,open('/home/claude/work/cad_S1.json','w'))
