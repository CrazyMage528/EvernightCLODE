import sys,json;sys.path.insert(0,'/home/claude/mech')
exec(open('vischeck.py').read().split("res={}")[0])
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP
items=[x.split(':') for x in sys.argv[1:]]
fig,axs=plt.subplots(1,len(items),figsize=(5*len(items),6))
for ax,(k,f) in zip(np.atleast_1d(axs),items):
    i=int(f)
    for n in artsil.ORDER:
        g=world_sil(n,i)
        for gg in getattr(g,'geoms',[g]): ax.add_patch(MP(np.array(gg.exterior.coords),closed=True,fc='#f6e0ea',ec='#c69',lw=0.5))
    front=[world_sil(ARTOF[b],i) for b in ARTOF if b in Z and Z[b]>=Z[k]];cov=unary_union(front+[BOXP])
    for gg in getattr(cov,'geoms',[cov]): ax.add_patch(MP(np.array(gg.exterior.coords),closed=True,fc='none',ec='b',lw=0.8))
    g=PARTS[k].world(i,SOL[k])
    for gg in getattr(g,'geoms',[g]): ax.add_patch(MP(np.array(gg.exterior.coords),closed=True,fc='#8c8',ec='g',alpha=0.6))
    v=g.difference(cov.buffer(0.3))
    for gg in getattr(v,'geoms',[v]):
        if gg.area>0.2: ax.add_patch(MP(np.array(gg.exterior.coords),closed=True,fc='r',ec='r'))
    b=g.bounds;ax.set_xlim(b[0]-25,b[2]+25);ax.set_ylim(b[1]-25,b[3]+25);ax.set_aspect('equal');ax.set_title('%s z%d frame %d'%(k,Z[k],i),fontsize=9)
plt.tight_layout();plt.savefig('visplot.png',dpi=55)
