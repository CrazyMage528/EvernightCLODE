import sys,json;sys.path.insert(0,'/home/claude/mech')
from v3pose import *
from artsil import SIL,ORDER,world_sil
from shapely.ops import unary_union
from shapely.geometry import box as sbox
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
pts={k:np.array(v) for k,v in json.load(open('v3pts.json')).items()}
LINKS=[('hG','hQ','head link'),('fRQ','fRG','fistR link'),('lLQ','lLG','legL link'),('lRQ','lRG','legR link'),('bLQ','bLG','braidL link'),('bRQ','bRG','braidR link')]
RODS=[('armL','aLQ'),('armR','aRQ'),('fistL','fLQ'),('rock','kU')]
fig,axs=plt.subplots(1,4,figsize=(24,8))
for ax,i in zip(axs,[0,13,27,40]):
    cov=unary_union([world_sil(n,i) for n in ORDER]+[sbox(-62,-44,62,-10)])
    for g in getattr(cov,'geoms',[cov]): x,y=g.exterior.xy;ax.fill(x,y,color='#f3d9e4',zorder=0)
    ax.add_patch(plt.Rectangle((-62,-44),124,34,color='#dddddd',zorder=0.5,alpha=0.7))
    for a,b,lab in LINKS: ax.plot([pts[a][i,0],pts[b][i,0]],[pts[a][i,1],pts[b][i,1]],'-',color='tab:blue',lw=2)
    for b,k in RODS: ax.plot([CR[b][i,0],pts[k][i,0]],[CR[b][i,1],pts[k][i,1]],'-',color='tab:red',lw=2)
    # bodies: connect pivots
    def seg(a,b,c='k'): ax.plot([a[0],b[0]],[a[1],b[1]],'-',color=c,lw=1)
    for k in ('headpiv','armLpiv','armRpiv','lLG','lRG','W','P'): seg(pts['P'][i],pts[k][i],'0.3')
    seg(pts['armLpiv'][i],pts['elbowL'][i],'g');seg(pts['armLpiv'][i],pts['aLQ'][i],'g');seg(pts['armRpiv'][i],pts['elbowR'][i],'g');seg(pts['armRpiv'][i],pts['aRQ'][i],'g')
    seg(pts['elbowL'][i],pts['fLQ'][i],'m');seg(pts['elbowR'][i],pts['fRQ'][i],'m')
    seg(pts['headpiv'][i],pts['hQ'][i],'c');seg(pts['headpiv'][i],pts['fRG'][i],'c');seg(pts['headpiv'][i],pts['brLpiv'][i],'c');seg(pts['headpiv'][i],pts['brRpiv'][i],'c')
    seg(pts['P'][i],pts['hG'][i],'orange');seg(CR['car'][i],pts['P'][i],'orange')
    for c in (GL,GR,GP): ax.add_patch(plt.Circle(c,18 if c is not GP else 9,fill=False,color='0.5'))
    ax.add_patch(plt.Circle(Wr,2,color='k'))
    for k,v in pts.items(): ax.plot(*v[i],'o',ms=4,color='k')
    for k in ('fLQ','bRQ','aLQ','aRQ','lLG','lRG','hG','bLG','bRG','W'): ax.annotate(k,v:=pts[k][i],fontsize=8)
    ax.set_aspect('equal');ax.set_xlim(-90,90);ax.set_ylim(-50,125);ax.set_title('frame %d'%i);ax.grid(alpha=0.3)
plt.tight_layout();plt.savefig('v3_layout.png',dpi=60)
