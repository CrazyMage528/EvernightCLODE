import sys;sys.path.insert(0,'/home/claude/mech');from bodies import *
def rot(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
from joints import pin
# body frames: use target driver frames; each body = (origin, angle). Pins in body frames from data:
SL=np.array([-2.4,17.3]);SR=np.array([-9.3,15.6]);Hb_t=np.array([-12.9,24.5])
_,Hb_h,_,_=pin('torso','head');Hb_h=pin('torso','head')[1]
EL_a=np.array([40.8,0]);ER_a=np.array([46.1,0])
EL_f=pin('armL','fistL')[1];ER_f=pin('armR','fistR')[1]
JL=np.array([25.15,-24.2]);JR=np.array([-38.56,-22.52])
LINKS=[('head',np.array([-13.3,-27.6]),'fistL',np.array([-14.6,-10.7])),('head',np.array([-5.3,-26.7]),'fistR',np.array([7.1,-11.2]))]
def Lk(a,pa,b,pb): return np.linalg.norm(world(a,pa)-world(b,pb),axis=1).mean()
LL=[Lk(*l) for l in LINKS]
def poses_from(ang,tor):
    # ang: armL, armR, fistL, fistR, head (radians); tor: (x,y,deg)
    To=tor[:2];Tr=rot(np.radians(tor[2]))
    P={}
    for nm,S,a in (('armL',SL,ang[0]),('armR',SR,ang[1])):
        P[nm]=(To+Tr@S,a)  # arm frame origin at shoulder (arm frame has pivot at 0)
    for nm,arm,Ea,Ef,a in (('fistL','armL',EL_a,EL_f,ang[2]),('fistR','armR',ER_a,ER_f,ang[3])):
        o,aa=P[arm];E=o+rot(aa)@Ea;P[nm]=(E-rot(a)@Ef,a)
    H=To+Tr@Hb_t;P['head']=(H-rot(ang[4])@Hb_h,ang[4])
    return P
def W(P,nm,p): o,a=P[nm];return o+rot(a)@p
def eqs(ang,tor,drive):
    P=poses_from(ang,tor);e=list(W(P,'fistL',JL)-W(P,'fistR',JR))
    for (a,pa,b,pb),L in zip(LINKS,LL): e.append(np.linalg.norm(W(P,a,pa)-W(P,b,pb))-L)
    e.append(drive(P));return np.array(e)
def solve_all(TOR,drive_fn,ang0):
    out=[];ang=ang0[0].copy()
    for i in range(N):
        ang=ang0[i].copy() if i==0 else ang
        for it in range(40):
            e=eqs(ang,TOR[i],lambda P:drive_fn(P,i))
            if np.abs(e).max()<1e-10: break
            Jm=np.zeros((5,5));h=1e-7
            for k in range(5):
                d=np.zeros(5);d[k]=h;Jm[:,k]=(eqs(ang+d,TOR[i],lambda P:drive_fn(P,i))-e)/h
            ang=ang-np.linalg.lstsq(Jm,e,rcond=None)[0]
        out.append(ang.copy())
    return np.array(out)
def target_angles():
    return np.radians(np.c_[D['armL'][:,2],D['armR'][:,2],D['fistL'][:,2],D['fistR'][:,2],D['head'][:,2]])
