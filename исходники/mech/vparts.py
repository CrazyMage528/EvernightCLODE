import sys;sys.path.insert(0,'/home/claude/mech');from v3parts import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP
fig,axs=plt.subplots(1,3,figsize=(27,10))
groups=[('D',['vs','car','hs2','rock','rodAL','rodAR','rodK','eccAL','eccAR','eccK','crkCar','crkHS2','crkVS','lnkH','lnkLL','lnkLR','lnkBL','lnkBR']),('M',['headL','armLb','armRb','lnkFR','lnkFL','legL','legR','braidL','braidR']),('F',['torso','armLf','head','fistL','fistR','collar'])]
cmap=plt.get_cmap('tab20')
for ax,(nm,names) in zip(axs,groups):
    for j,k in enumerate(names):
        g=PARTS[k].world(0)
        for gg in getattr(g,'geoms',[g]):
            ax.add_patch(MP(np.array(gg.exterior.coords),closed=True,fc=cmap(j%20),ec='k',alpha=0.45,lw=0.8))
        c=np.array(g.centroid.coords)[0];ax.annotate(k,c,fontsize=9)
    for c in (GLc,GRc,GPc): ax.add_patch(plt.Circle(c,15 if c is not GPc else 7.5,fill=False,ls='--'))
    ax.add_patch(plt.Rectangle((-62,-44),124,34,fill=False,ec='r'))
    ax.set_xlim(-90,90);ax.set_ylim(-50,130);ax.set_aspect('equal');ax.set_title(nm)
plt.tight_layout();plt.savefig('vparts.png',dpi=50)
