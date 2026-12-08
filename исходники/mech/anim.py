import sys,json;sys.path.insert(0,'/home/claude/mech');from v3parts import *
import artsil
from artsil import world_sil
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP
Z=json.load(open('v3z.json'));top=max(Z.values())
cm=plt.get_cmap('viridis')
SOL={k:(lambda P,C:P.difference(C))(*pt.poly()) for k,pt in PARTS.items()}
frames=[]
import io
from PIL import Image
for i in range(0,N,2):
    fig,ax=plt.subplots(figsize=(6,7.2))
    for n in artsil.ORDER:
        g=world_sil(n,i)
        for gg in getattr(g,'geoms',[g]): ax.add_patch(MP(np.array(gg.exterior.coords),closed=True,fc='none',ec='#d08',lw=0.6,alpha=0.6))
    ax.add_patch(plt.Rectangle((-62,-75),124,65,fc='#eee',ec='#999',lw=0.5,zorder=0))
    for k in sorted(PARTS,key=lambda k:Z.get(k,0)):
        if k not in Z: continue
        g=PARTS[k].world(i,SOL[k]);c=cm(Z[k]/top)
        for gg in getattr(g,'geoms',[g]):
            ax.add_patch(MP(np.array(gg.exterior.coords),closed=True,fc=c,ec='k',lw=0.4,alpha=0.75))
    for c_,r_ in ((GLc,15),(GRc,15),(GPc,7.5)): ax.add_patch(plt.Circle(c_,r_,fill=False,ls='--',lw=0.6,color='0.4'))
    ax.set_xlim(-80,80);ax.set_ylim(-78,130);ax.set_aspect('equal');ax.axis('off')
    ax.set_title('кадр %d/54'%i,fontsize=9)
    buf=io.BytesIO();plt.savefig(buf,dpi=80,bbox_inches='tight');plt.close(fig);buf.seek(0);frames.append(Image.open(buf).convert('P',palette=Image.ADAPTIVE))
frames[0].save('v3_mech.gif',save_all=True,append_images=frames[1:],duration=60,loop=0)
frames[0].convert('RGB').save('v3_mech_f0.png')
print(len(frames))
