import sys;sys.path.insert(0,'/home/claude/mech');from upper import *
A0=target_angles()
# drive: armR eccentric rod from O1(0,-20): Q arm(-21.0,-46.6) e 5.3 ph 235 L 21.9  (Q in arm frame relative to pivot -> arm frame pivot at 0, so Qb=Q)
x=np.load('eccfix_armR_1.npy');Qb=np.array(x[:2]);e_,ph,L=x[2],x[3],x[4]
def drive(P,i):
    G=np.array([0+e_*np.cos(t[i]+ph),-20+e_*np.sin(t[i]+ph)]);return np.linalg.norm(W(P,'armR',Qb)-G)-L
# check residuals at target
r=[eqs(A0[i],D['torso'][i],lambda P:drive(P,i)) for i in range(N)];r=np.array(r);print('constraint residual at target (mm): max per eq',np.abs(r).max(0).round(2))
S=solve_all(D['torso'],drive,A0);d=np.degrees(S-A0);d=(d+180)%360-180
print('U2 angle errors max deg [armL armR fistL fistR head]:',np.abs(d).max(0).round(2),'rms',np.sqrt((d**2).mean(0)).round(2))
