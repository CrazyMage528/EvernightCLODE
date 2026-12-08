import sys,os;sys.path.insert(0,'/home/claude/mech')
import numpy as np,v5sim as M
from load import D
q=np.array([M.P0[k] for k in M.KEYS]);out,ex=M.simulate(q)
W=lambda a:(a+180)%360-180
for s in ('L','R'):
    es=W(out['fist'+s][:,2]-out['arm'+s][:,2]);ea=W(D['fist'+s][:,2]-D['arm'+s][:,2]);d=W(es-ea)
    ra=np.ptp(np.unwrap(np.radians(ea)));rs=np.ptp(np.unwrap(np.radians(es)))
    print('elbow %s: author swing %.1f deg, ours %.1f deg, max diff %.1f'%(s,np.degrees(ra),np.degrees(rs),np.abs(d).max()))
sa=W(D['legL'][:,2]-D['legR'][:,2]);ss=W(out['legL'][:,2]-out['legR'][:,2])
print('leg spread: author %.1f..%.1f   ours %.1f..%.1f'%(sa.min(),sa.max(),ss.min(),ss.max()))
for c in ('legL','legR'): print(c,'author %.1f..%.1f ours %.1f..%.1f'%(W(D[c][:,2]).min(),W(D[c][:,2]).max(),W(out[c][:,2]).min(),W(out[c][:,2]).max()))
