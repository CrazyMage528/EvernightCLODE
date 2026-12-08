import sys;sys.path.insert(0,'/home/claude/mech');from v3sim import *
from scipy.optimize import least_squares
p_,c_,err,_=pin('fistL','fistR');JT=world('fistL',p_)
def Jsim(q,TOR=TORSO):
    mx,my,sa,y0,a,f=q;out=[]
    for i in range(N):
        o=TOR[i,:2];Rm=rot(np.radians(TOR[i,2]));S=o+Rm@[mx,my];d=Rm@[np.cos(sa),np.sin(sa)]
        Y=y0+a*np.cos(2*t[i]+f);s=(Y-S[1])/d[1];out.append(S+s*d)
    return np.array(out)
def r2(q): return (Jsim(q)-JT).ravel()
Jt=np.array([rot(-np.radians(TORSO[i,2]))@(JT[i]-TORSO[i,:2]) for i in range(N)]);m=Jt.mean(0);U,S_,Vt=np.linalg.svd(Jt-m);sa=np.arctan2(Vt[0][1],Vt[0][0])
r=least_squares(r2,[m[0],m[1],sa,43.3,9.75,-2.75]);e=r.fun.reshape(N,2)
print('J via torso slot + VS2: rms %.2f max %.2f'%(np.sqrt((e**2).sum(1).mean()),np.linalg.norm(e,axis=1).max()),'params',r.x.round(3),'slot angle deg %.1f'%np.degrees(r.x[2]))
np.save('st2.npy',r.x)
