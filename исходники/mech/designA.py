import sys;sys.path.insert(0,'/home/claude/mech');from bodies import *
from scipy.optimize import least_squares
KP=np.array([[-12.9,24.5],[-2.4,17.3],[-9.3,15.6],[-12,-30],[12,-30],[0,0]])
TT=D['torso'].copy();TGT=np.stack([world('torso',p) for p in KP],1);JT=D['J'][:,:2]
def rot(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
NAMES=['aX','fX','xJ','yJ0','aJ','fJ','yT0','aT','fT','Tbx','Tby','Abx','Aby','Cx','Cy','L','Sx','Sy','sa']
def unpack(q): return dict(zip(NAMES,q))
def drives(p):
    X=p['aX']*np.cos(t+p['fX']);J=np.c_[X+p['xJ'],p['yJ0']+p['aJ']*np.cos(2*t+p['fJ'])]
    YT=p['yT0']+p['aT']*np.cos(2*t+p['fT']);return X,J,YT
def eqs(pose,i,p,J,YT):
    x,y,ph=pose;Rm=rot(ph);T=np.array([x,y]);Aw=T+Rm@[p['Abx'],p['Aby']];Tw=T+Rm@[p['Tbx'],p['Tby']]
    Sw=T+Rm@[p['Sx'],p['Sy']];dw=Rm@[np.cos(p['sa']),np.sin(p['sa'])]
    e1=np.linalg.norm(Aw-[p['Cx'],p['Cy']])-p['L'];e2=Tw[1]-YT[i];v=J[i]-Sw;e3=v[0]*dw[1]-v[1]*dw[0]
    return np.array([e1,e2,e3])
def solve(p,ret_pose=False):
    X,J,YT=drives(p);poses=[];pose=np.array([TT[0,0],TT[0,1],np.radians(TT[0,2])])
    for i in range(N):
        pose=np.array([TT[i,0],TT[i,1],np.radians(TT[i,2])]) if i==0 else pose
        for it in range(30):
            e=eqs(pose,i,p,J,YT)
            if np.abs(e).max()<1e-9: break
            Jm=np.zeros((3,3));h=1e-6
            for k in range(3):
                dp=np.zeros(3);dp[k]=h;Jm[:,k]=(eqs(pose+dp,i,p,J,YT)-e)/h
            try: pose=pose-np.linalg.solve(Jm,e)
            except np.linalg.LinAlgError: return None
        if np.abs(e).max()>1e-5: return None
        poses.append(pose.copy())
    return np.array(poses),J
def kp(poses): return np.stack([poses[:,None,:2]+np.einsum('nij,kj->nki',np.array([rot(a) for a in poses[:,2]]),KP)],0)[0]
def resid(q):
    p=unpack(q);s=solve(p)
    if s is None: return np.full(N*len(KP)*2+N*2,30.)
    poses,J=s;return np.r_[(kp(poses)-TGT).ravel(),0.7*(J-JT).ravel()]
if __name__=='__main__':
    Jy=np.load('Jyoke.npy');q1=np.load('k1b_20.npy')
    # torso point T: choose (-10.2,5.6), fit its y to 2x sinusoid
    Tb=np.array([-10.2,5.6]);Ty=world('torso',Tb)[:,1];F=np.fft.rfft(Ty)/N*2
    Jt=local('torso',JT);m=Jt.mean(0);U,S_,Vt=np.linalg.svd(Jt-m);sa=np.arctan2(Vt[0][1],Vt[0][0])
    Ab=np.array([-3.95,-34.27]);C=np.array([-1.16,-21.01]);L=15.36
    q0=[Jy[1],Jy[2],Jy[0],Jy[3],Jy[4],Jy[5],Ty.mean(),abs(F[2]),np.angle(F[2]),*Tb,*Ab,*C,L,*m,sa]
    r=least_squares(resid,q0,max_nfev=400,x_scale='jac')
    e=r.fun[:N*len(KP)*2].reshape(N,len(KP),2);ej=r.fun[N*len(KP)*2:].reshape(N,2)/0.7
    print('Design A torso err rms %.2f max %.2f | J err rms %.2f max %.2f'%(np.sqrt((e**2).sum(2).mean()),np.linalg.norm(e,axis=2).max(),np.sqrt((ej**2).sum(1).mean()),np.linalg.norm(ej,axis=1).max()))
    for k,v in unpack(r.x).items(): print(' %s=%.2f'%(k,v),end='')
    print();np.save('dA.npy',r.x)
