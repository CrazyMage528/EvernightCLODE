import sys;sys.path.insert(0,'.');from k1 import *
YMAX=float(sys.argv[1]) if len(sys.argv)>1 else 20
def res2(q):
    r=res(q);px,py,x0,ax,fx,y0,ay,fy,axb,ayb,cx,cy=q
    At=world('torso',np.array([axb,ayb]));L=np.linalg.norm(At-[cx,cy],axis=1).mean()
    pen=[10*max(0,cy-YMAX),10*max(0,y0-YMAX),10*max(0,8-L),10*max(0,abs(cx)-40)]
    return np.r_[r,pen]
rng=np.random.default_rng(2);best=None
for trial in range(50):
    px,py=rng.uniform(-25,25),rng.uniform(-80,-10)
    P=world('torso',np.array([px,py]));Fx=np.fft.rfft(P[:,0])/N*2;Fy=np.fft.rfft(P[:,1])/N*2
    ab=[-3.95,-34.3] if trial%2==0 else [rng.uniform(-30,30),rng.uniform(-80,10)]
    C0=[-1.16,-21] if trial%2==0 else [rng.uniform(-30,30),rng.uniform(-80,YMAX)]
    q0=[px,py,P[:,0].mean(),abs(Fx[1]),np.angle(Fx[1]),P[:,1].mean(),abs(Fy[2]),np.angle(Fy[2]),*ab,*C0]
    try: r=least_squares(res2,q0,max_nfev=1500)
    except Exception: continue
    rms=np.sqrt(np.mean(res(r.x)**2))
    if best is None or rms<best[0]: best=(rms,r.x)
rms,q=best;o=sim_k1(q);err=np.linalg.norm(o-TGT,axis=2)
px,py,x0,ax,fx,y0,ay,fy,axb,ayb,cx,cy=q;At=world('torso',np.array([axb,ayb]))
print('K1 constrained (ymax %.0f): rms %.3f max %.2f'%(YMAX,rms,err.max()))
print(' XY pin torso(%.1f,%.1f): X=%.1f+%.2f cos(t%+.0f)  Y=%.1f+%.2f cos(2t%+.0f)'%(px,py,x0,ax,np.degrees(fx),y0,ay,np.degrees(fy)))
print(' rocker: torso(%.1f,%.1f) to ground (%.1f,%.1f) L=%.1f'%(axb,ayb,cx,cy,np.linalg.norm(At-[cx,cy],axis=1).mean()))
np.save('k1b_%d.npy'%YMAX,q)
