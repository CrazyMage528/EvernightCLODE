import sys,json;sys.path.insert(0,'/home/claude/mech');from v3sim import *
import gearfit
from gearfit import fitfix
Qj=json.load(open('v3q.json'));q=np.array([Qj.get(k,P0[k]) for k in KEYS]);out,ex=simulate(q)
gearfit.D['CAR']=np.c_[ex['P'],np.zeros(N)];gearfit.PAR['torso']=('CAR',[0,0])
import multiprocessing as mp
def job(a):
    O,dr,emax=a;x,rms,mx,pen=fitfix('torso',O,1,dr,n=40,emax=emax,qmax=70);return O,dr,x,rms,mx,pen
if __name__=='__main__':
    with mp.Pool(2) as p:
        for O,dr,x,rms,mx,pen in p.imap(job,[((-15.,-57.),1,11.5),((15.,-57.),-1,11.5)]):
            print('torso ecc',O,'rms %.2f max %.2f pen %s'%(rms,mx,np.round(pen,2)),'Q(%.1f,%.1f) e %.1f ph %.2f L %.1f'%tuple(x),flush=True)
