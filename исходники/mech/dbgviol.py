import sys,json;sys.path.insert(0,'/home/claude/mech')
exec(open('v3layers.py').read().split("# blockers per pin")[0])
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP
V=[tuple(v.split(',')) for v in sys.argv[1:]]
fig,axs=plt.subplots(1,len(V),figsize=(7*len(V),7))
axs=np.atleast_1d(axs)
for ax,(a,b,c) in zip(axs,V):
    for (pa,pb,tr,r) in PINS:
        if (pa,pb)!=(a,b): continue
        fr=[fi for fi,i in enumerate(FR) if c in WP and WP[c][fi].intersects(Point(*tr[i]).buffer(r+0.4))]
        fi=fr[0] if fr else 0;i=FR[fi]
        for k,col in [x for x in ((a,'tab:blue'),(b,'tab:green'),(c,'tab:red')) if x[0] in WP]:
            g=WP[k][fi]
            for gg in getattr(g,'geoms',[g]): ax.add_patch(MP(np.array(gg.exterior.coords),closed=True,fc=col,alpha=0.3,ec=col))
        ax.plot(tr[:,0],tr[:,1],'k-',lw=0.8);ax.plot(*tr[i],'ko')
        ax.set_title('%s->%s through %s, frames %s'%(a,b,c,[FR[x] for x in fr][:6]),fontsize=9);ax.set_aspect('equal');ax.autoscale()
plt.tight_layout();plt.savefig('dbgviol.png',dpi=55)
