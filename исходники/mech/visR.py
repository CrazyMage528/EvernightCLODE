import sys;sys.path.insert(0,'/home/claude/mech');from cfit2 import *
import artsil,cover2
from artsil import world_sil
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
R=np.load('qreg_fistR.npy');x=np.array([10.1,-11.5,-1.0,-28.6,43.3])
fig,axs=plt.subplots(1,4,figsize=(24,7))
for ax,i in zip(axs,[0,13,27,40]):
    for n,c in (('p_платье_wb','#444'),('линза','#bbb'),('накладка','#666'),('g_голова','#f4c'),('g_рука_П','#48f'),('g_рука_Л','#4c4'),('g_воротник','#fa0')):
        g=world_sil(n,i)
        for gg in getattr(g,'geoms',[g]): xx,yy=gg.exterior.xy;ax.fill(xx,yy,color=c,alpha=0.35);ax.plot(xx,yy,color=c,lw=1)
    d=D['fistR'][i];c_,s_=np.cos(np.radians(d[2])),np.sin(np.radians(d[2]));P=np.c_[d[0]+c_*R[:,0]-s_*R[:,1],d[1]+s_*R[:,0]+c_*R[:,1]];ax.plot(P[:,0],P[:,1],'.',ms=1,color='r')
    E=wpt(D['armR'],np.array([46.1,0.]))[i];ax.plot(E[0],E[1],'ko')
    Q=d[:2]+np.array([[c_,-s_],[s_,c_]])@x[:2];G=wpt(D['head'],x[2:4])[i];ax.plot([Q[0],G[0]],[Q[1],G[1]],'k-',lw=2)
    ax.set_aspect('equal');ax.set_xlim(-60,90);ax.set_ylim(0,130);ax.set_title(str(i))
plt.tight_layout();plt.savefig('visR.png',dpi=55)
