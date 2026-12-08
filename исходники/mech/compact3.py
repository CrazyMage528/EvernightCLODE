import numpy as np
from scipy.optimize import least_squares
exec(open('/home/claude/mech/compact1.py').read().split("xs=np.arange")[0])
def crank(O,r,ph,s): return np.c_[O[0]+r*np.cos(t+ph),O[1]+s*r*np.sin(t+ph)]
rows=[]
for ox in np.arange(-40,41,4.0):
    for oy in np.arange(-40,1,4.0):
        for r in (4,6,8,10,12):
            for s in (1,-1):
                for ph in np.radians(np.arange(0,360,15)):
                    Cw=crank((ox,oy),r,ph,s);Pl=local('torso',Cw);(cr,c,Rr),(lr,m,d)=circfit(Pl)
                    rows.append((min(cr,lr),cr,lr,ox,oy,r,s,ph,c,Rr,np.ptp(Pl,0).max()))
rows.sort(key=lambda z:z[0])
for z in rows[:12]:
    print('res %.2f (circ %.2f line %.2f) O (%.0f,%.0f) r %d s %+d ph %.0f | torso arc center %s R %.1f travel %.0f'%(z[0],z[1],z[2],z[3],z[4],z[5],z[6],np.degrees(z[7]),z[8].round(1),z[9],z[10]))
np.save('/tmp/crk.npy',np.array([z[:8] for z in rows[:200]],float))
