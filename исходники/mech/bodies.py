import sys;sys.path.insert(0,'/home/claude/mech');from load import *
q=np.load('/home/claude/mech/k1b_20.npy');px,py,x0,ax,fx,y0,ay,fy=q[:8]
D['HS']=np.c_[ax*np.cos(t+fx),np.zeros(N),np.zeros(N)]
D['VS']=np.c_[np.zeros(N),ay*np.cos(2*t+fy),np.zeros(N)]
from joints import pin
p,c,err,_=pin('fistL','fistR');D['J']=np.c_[world('fistL',p),np.zeros(N)]
axb,ayb,cx,cy=q[8:12];_A=world('torso',np.array([axb,ayb]));_ang=np.degrees(np.unwrap(np.arctan2(_A[:,1]-cy,_A[:,0]-cx)))
D['ROCK']=np.c_[np.full(N,cx),np.full(N,cy),_ang]
_Jy=np.load('/home/claude/mech/Jyoke.npy')
D['VSJ']=np.c_[np.zeros(N),_Jy[4]*np.cos(2*t+_Jy[5]),np.zeros(N)]
D['HSJ']=np.c_[_Jy[1]*np.cos(t+_Jy[2]),np.zeros(N),np.zeros(N)]
