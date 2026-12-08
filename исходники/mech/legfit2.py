import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
PIV=np.tile([-12,-34.5],(N,1));T=D['legL'][:,2]
rng=np.random.default_rng(0);best=None
def res(q):
    Qx,Qy,gx,gy,L=q;Qb=np.array([Qx,Qy]);G=np.c_[D['HS'][:,0]+gx,np.full(N,gy)];th,tm=solve_angle(PIV,Qb,G,L,T)
    if th is None: return np.full(N+3,20.)
    e=(th-T+180)%360-180;nq=np.linalg.norm(Qb)
    return np.r_[e,5*max(0,0.5-tm),max(0,nq-40)+max(0,8-nq),max(0,gy-5)+max(0,-50-gy)+max(0,8-L)]
for j in range(80):
    q0=[rng.uniform(-20,20),rng.uniform(5,40),rng.uniform(-40,40),rng.uniform(-50,5),rng.uniform(10,50)]
    r=least_squares(res,q0,max_nfev=400)
    if best is None or r.cost<best.cost: best=r
e=best.fun[:N];print('legL link HS (bounded): rms %.2f max %.2f'%(np.sqrt((e**2).mean()),np.abs(e).max()),best.x.round(2),best.fun[N:].round(2));np.save('legL_HS2.npy',best.x)
