import numpy as np
exec(open('/home/claude/mech/load.py').read())
def wpath(B,p): return world(B,np.asarray(p,float))
def circ1x(P):
    Z=P[:,0]+1j*P[:,1];C=np.fft.fft(Z)/N
    best=None
    for k in (1,-1):
        fit=C[0]+C[k]*np.exp(1j*k*t);r=np.abs(Z-fit)
        if best is None or r.max()<best[0]: best=(r.max(),np.sqrt((r**2).mean()),k,C[0],C[k])
    return best
def circfit(P):
    x,y=P[:,0],P[:,1];A=np.c_[2*x,2*y,np.ones(N)];b=x*x+y*y
    s=np.linalg.lstsq(A,b,rcond=None)[0];c=s[:2];R=np.sqrt(s[2]+c@c)
    d=np.linalg.norm(P-c,axis=1)-R
    # line fit
    m=P.mean(0);u,sv,vt=np.linalg.svd(P-m);dl=(P-m)@vt[1]
    return (np.abs(d).max(),c,R),(np.abs(dl).max(),m,vt[0])
xs=np.arange(-60,61,2.0);ys=np.arange(-70,91,2.0)
resA=[];resB=[]
for x in xs:
    for y in ys:
        P=wpath('torso',[x,y]);a=circ1x(P);(cr,c,Rr),(lr,m,dd)=circfit(P)
        resA.append((a[0],x,y,a[2],abs(a[4]),a[3]));resB.append((min(cr,lr) if Rr<200 else lr,cr,lr,x,y,c,Rr))
resA.sort(key=lambda r:r[0]);resB.sort(key=lambda r:r[0])
print('best pure-1x circle points (ring on eccentric): max res, body xy, dir, e, center')
for r in resA[:8]: print('  %.2f  (%5.1f,%5.1f) dir %+d e %.1f O (%.1f,%.1f)'%(r[0],r[1],r[2],r[3],r[4],r[5].real,r[5].imag))
print('best circle/line points (arc slot or rocker in the wall):')
for r in resB[:12]: print('  %.2f circ %.2f line %.2f (%5.1f,%5.1f) center (%.1f,%.1f) R %.1f'%(r[0],r[1],r[2],r[3],r[4],r[5][0],r[5][1],r[6]))
np.save('/tmp/resA.npy',np.array([(r[0],r[1],r[2]) for r in resA]));np.save('/tmp/resB.npy',np.array([(r[0],r[3],r[4]) for r in resB]))
print('--- far circle points (>25 mm from (-4,-30)) ---')
far=[r for r in resB if np.hypot(r[3]+4,r[4]+30)>25]
for r in far[:10]: print('  %.2f circ %.2f line %.2f (%5.1f,%5.1f) center (%.1f,%.1f) R %.1f'%(r[0],r[1],r[2],r[3],r[4],r[5][0],r[5][1],r[6]))
print('--- best straight-line points ---')
L=sorted(resB,key=lambda r:r[2])
for r in L[:6]: print('  line %.2f (%5.1f,%5.1f)'%(r[2],r[3],r[4]))
# torso point world positions for reference
for p in ([-4,-30],[0,0]): P=wpath('torso',p);print('torso pt',p,'world mean',P.mean(0).round(1),'ptp',np.ptp(P,0).round(1))
