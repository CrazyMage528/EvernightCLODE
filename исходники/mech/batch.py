import sys;sys.path.insert(0,'/home/claude/mech');from cfit import *
from joints import pin
import multiprocessing as mp
q=np.load('k1b_20.npy');Pw=world('torso',q[:2]);D['SHOE']=np.c_[Pw,np.zeros(N)];D['braidR']=D['braidRm']
PAR={'legL':('world',[-12,-34.5]),'armL':('torso',[-2.4,17.3]),'armR':('torso',[-9.3,15.6]),'fistL':('armL',[40.8,0]),'fistR':('armR',[46.1,0]),
     'braidL':('head',[-13.9,-11.5]),'braidR':('head',[13.9,-18.1])}
def job(a):
    body,mem=a;parent,pp=PAR[body]
    try:
        x,rms,mx,pen=cfit(body,parent,pp,mem,n=30,qmax=45,lmin=8)
        G=wpt(D[mem],x[2:4]);return '%-7s->%-6s rms %5.2f max %5.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s Gy %.0f..%.0f'%(body,mem,rms,mx,*x[:5],np.round(pen,2),G[:,1].min(),G[:,1].max())
    except Exception as e: return '%s %s ERR %s'%(body,mem,e)
jobs=[(b,m) for b,ms in (('legL',('SHOE','torso','HS','VS','legR')),('braidL',('torso','armL','armR','fistL','fistR','SHOE','world')),('braidR',('torso','armL','armR','fistL','fistR','SHOE','world')),
      ('fistL',('head','torso','SHOE','armR','world')),('fistR',('head','torso','SHOE','armL','world')),('armL',('HS','world','head','VS')),('armR',('HS','world','head','VS'))) for m in ms]
with mp.Pool(8) as p:
    for r in p.imap(job,jobs): print(r,flush=True)
