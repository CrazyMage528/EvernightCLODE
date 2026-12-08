import sys;sys.path.insert(0,'/home/claude/mech');from stage2 import *
def circ_int(A,ra,B,rb,ref):
    d=np.linalg.norm(B-A);a=(ra**2-rb**2+d**2)/(2*d);h=np.sqrt(max(ra**2-a**2,0));e=(B-A)/d;n=np.array([-e[1],e[0]])
    c1=A+a*e+h*n;c2=A+a*e-h*n;return c1 if np.linalg.norm(c1-ref)<np.linalg.norm(c2-ref) else c2
ARM={'L':dict(S=np.array([-2.4,17.3]),lu=40.8,Ef=np.array([-3.8,-22.9]),Jf=np.array([25.15,-24.2]),fist='fistL',arm='armL'),
     'R':dict(S=np.array([-9.3,15.6]),lu=46.1,Ef=np.array([12.2,-22.9]),Jf=np.array([-38.56,-22.52]),fist='fistR',arm='armR')}
def arms(TOR,J):
    out={}
    for s,a in ARM.items():
        lf=np.linalg.norm(a['Jf']-a['Ef']);Eref=world(a['arm'],np.array([a['lu'],0]))
        poses=[]
        for i in range(N):
            S=TOR[i,:2]+rot(np.radians(TOR[i,2]))@a['S'];E=circ_int(S,a['lu'],J[i],lf,Eref[i])
            # fist pose: maps Ef->E, Jf->J
            vf=a['Jf']-a['Ef'];vw=J[i]-E;ang=np.arctan2(vw[1],vw[0])-np.arctan2(vf[1],vf[0]);o=E-rot(ang)@a['Ef']
            poses.append([*o,np.degrees(ang)])
        out[s]=np.array(poses)
    return out
def fist_err(F):
    r={}
    for s,a in ARM.items():
        T=D[a['fist']];e=F[s][:,:2]-T[:,:2];da=(F[s][:,2]-T[:,2]+180)%360-180
        # error at fist center: use point offset typical fist center (0,0) in fist frame -> origin
        r[s]=(np.sqrt((e**2).sum(1).mean()),np.linalg.norm(e,axis=1).max(),np.sqrt((da**2).mean()),np.abs(da).max())
    return r
if __name__=='__main__':
    q=np.load('st2.npy');J=Jsim(q)
    print('arms from sim torso+J:',{k:np.round(v,2) for k,v in fist_err(arms(TORSO,J)).items()})
    print('arms from TARGET torso+J:',{k:np.round(v,2) for k,v in fist_err(arms(D['torso'],JT)).items()})
