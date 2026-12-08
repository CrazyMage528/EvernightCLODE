import sys;sys.path.insert(0,'/home/claude/mech');from v3sim import *
from cover import X0,Y1,RES
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
q=np.array([P0[k] for k in KEYS]);out,ex=simulate(q);T=track(out,ex,dict(zip(KEYS,q)))
fig,axs=plt.subplots(1,4,figsize=(24,8))
for ax,i in zip(axs,[0,13,27,40]):
    F=SDF['ALL'][i];ax.imshow(F<0,extent=[X0,X0+F.shape[1]*RES,Y1-F.shape[0]*RES,Y1],cmap='Greys',alpha=0.4)
    G=SDF['MID'][i];ax.contour(np.linspace(X0,X0+G.shape[1]*RES,G.shape[1]),np.linspace(Y1,Y1-G.shape[0]*RES,G.shape[0]),G,[0],colors='b')
    for k,v in T.items():
        if k.startswith('_'): continue
        ax.plot(*v[i],'r.');ax.annotate(k,v[i],fontsize=7)
    for fld,segs in SEGS.items():
        for a,b in segs: ax.plot([T[a][i,0],T[b][i,0]],[T[a][i,1],T[b][i,1]],'-',color='g' if fld=='ALL' else 'm',lw=1)
    ax.set_xlim(-90,90);ax.set_ylim(-50,130);ax.set_title(str(i))
plt.tight_layout();plt.savefig('dbgcov.png',dpi=55)
