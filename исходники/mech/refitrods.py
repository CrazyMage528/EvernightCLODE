import sys,json;sys.path.insert(0,'/home/claude/mech');from gearfit import *
import multiprocessing as mp
GLn=(-20.,-22.);GRn=(10.,-22.)
def job(a):
    b,O,dr=a;x,rms,mx,pen=fitfix(b,O,1,dr,n=30,emax=11.5,qmax=60);return b,x,rms,mx,pen
if __name__=='__main__':
    with mp.Pool(2) as p:
        for b,x,rms,mx,pen in p.imap(job,[('armL',GRn,-1),('armR',GLn,1)]):
            print(b,'rms %.2f max %.2f pen %s'%(rms,mx,np.round(pen,2)),'Q(%.1f,%.1f) e %.1f ph %.2f L %.1f'%tuple(x));np.save('rf3_%s.npy'%b,x)
