import sys,json,pickle;sys.path.insert(0,'/home/claude/mech')
from v3parts import *
from modelcover import ARTB
from cover import RES,X0,Y1,WPX,HPX,rast
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP
MM=dict(np.load('modelmasks.npz'));Z=json.load(open('v3z.json'))
items=[x.split(':') for x in sys.argv[1:]]
fig,axs=plt.subplots(1,len(items),figsize=(5*len(items),6))
for ax,(k,f) in zip(np.atleast_1d(axs),items):
    i=int(f);pt=PARTS[k];P,C=pt.poly();S=P.difference(C)
    cov=MM['box'][i].copy()
    for b in ARTB:
        if Z.get(b,99)>=Z[k]: cov|=MM[b][i]
    allc=MM['box'][i].copy()
    for b in ARTB: allc|=MM[b][i]
    ext=[X0,X0+WPX*RES,Y1-HPX*RES,Y1]
    ax.imshow(allc,extent=ext,cmap='Reds',alpha=0.15);ax.contour(np.linspace(X0,X0+WPX*RES,WPX),np.linspace(Y1,Y1-HPX*RES,HPX),cov,[0.5],colors='b',linewidths=0.8)
    g=pt.world(i,S)
    for gg in getattr(g,'geoms',[g]): ax.add_patch(MP(np.array(gg.exterior.coords),closed=True,fc='#8c8',ec='g',alpha=0.6))
    m=rast(g);vis=(m>0)&(cov==0);ys,xs=np.nonzero(vis);ax.plot(X0+xs*RES,Y1-ys*RES,'r.',ms=1)
    b=g.bounds;ax.set_xlim(b[0]-25,b[2]+25);ax.set_ylim(b[1]-25,b[3]+25);ax.set_aspect('equal');ax.set_title('%s z%d frame %d'%(k,Z[k],i),fontsize=9)
plt.tight_layout();plt.savefig('visplot2.png',dpi=55)
