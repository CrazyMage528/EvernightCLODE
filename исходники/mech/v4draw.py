# Concept animation of the compact v4 mechanism: art silhouettes (faint) + mechanism schematic.
import sys,json,os;sys.path.insert(0,'/home/claude/mech')
import numpy as np
import v4sim as M
import artsil
from shapely import affinity
from shapely.geometry import Polygon
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MP,Circle,Rectangle,FancyBboxPatch
from load import N,t
q=np.array([M.P0[k] for k in M.KEYS]);p=dict(zip(M.KEYS,q));OUT,EX=M.simulate(q)
rot=M.rot;tw=M.to_world
ART=[('лист_коса_Л','braidL',(0,0)),('лист_коса_П','braidR',(0,0)),('лист_нога_Л','legL',(1.56,0.2)),('лист_нога_П','legR',(0,0)),
     ('p_платье_wb','torso',(0,0)),('накладка','armR',(0,0)),('линза','armL',(0,0)),('g_голова','head',(-6.7,-30.54)),
     ('g_рука_Л','fistL',(0,0)),('g_рука_П','fistR',(0,0)),('g_воротник','armR',(0,0))]
def art_world(n,b,off,i):
    g=affinity.translate(artsil.SIL[n][1],*off);pose=OUT[b][i];g=affinity.rotate(g,pose[2],origin=(0,0));return affinity.translate(g,pose[0],pose[1])
def holder_pose(h,i): return M.frame_pose(h,OUT,EX,i)
def slot_world(c,i):
    k=M.PREF[c];h=M.HOLD[c];Qw=np.array([tw(OUT[c][j],[p[k+'Qx'],p[k+'Qy']]) for j in range(N)])
    hp=[holder_pose(h,j) for j in range(N)]
    Ql=np.array([rot(-np.radians(hp[j][2]))@(Qw[j]-hp[j][:2]) for j in range(N)])
    G=np.array([p[k+'Gx'],p[k+'Gy']]);a=np.arctan2(Ql[:,1]-G[1],Ql[:,0]-G[0]);a=np.unwrap(a)
    aa=np.linspace(a.min(),a.max(),30);L=p[k+'L'];arc=G[None]+L*np.c_[np.cos(aa),np.sin(aa)]
    return np.array([tw(hp[i],x) for x in arc]),tw(OUT[c][i],[p[k+'Qx'],p[k+'Qy']])
COL={'torso':'#4a7fb5','head':'#c0504d','armL':'#8064a2','armR':'#8064a2','fistL':'#f79646','fistR':'#f79646','legL':'#4bacc6','legR':'#4bacc6','braidL':'#9bbb59','braidR':'#9bbb59'}
PIVOT={'head':('torso','head_t'),'armL':('torso','armL_t'),'armR':('torso','armR_t'),'fistL':('armL','elL_a'),'fistR':('armR','elR_a'),'legL':('world','legL_w'),'legR':('world','legR_w'),'braidL':('head','brL_h'),'braidR':('head','brR_h')}
O=np.array([p['gx'],p['gy']])
def draw(ax,i,with_art=True):
    ax.add_patch(FancyBboxPatch((-42,-44),84,44,boxstyle='round,pad=0,rounding_size=12',fc='#f4f4f4',ec='#bbb',lw=1,zorder=0))
    if with_art:
        for n,b,off in ART:
            g=art_world(n,b,off,i)
            for gg in getattr(g,'geoms',[g]): ax.add_patch(MP(np.array(gg.exterior.coords),closed=True,fc='#e9d5dc',ec='#caa',lw=0.5,alpha=0.55,zorder=1))
    ax.add_patch(Rectangle((-62,-44),124,34,fc='#d9cfc0',ec='#a99',lw=1,alpha=0.55 if with_art else 0.25,zorder=2))
    # main gear + motor pinion
    th=t[i]
    ax.add_patch(Circle(O,19,fc='#f3d9a0',ec='#b8963e',lw=1.2,zorder=3));ax.add_patch(Circle(O+np.array([-28.5,0]),9.5,fc='#f3d9a0',ec='#b8963e',lw=1,zorder=3))
    K1=O+p['A1']*np.array([np.cos(th+p['f1']),np.sin(th+p['f1'])]);K2=EX['W'][i];K3=EX['K3'][i]
    for K,c in ((K1,'k'),(K2,'#4a7fb5'),(K3,'#9bbb59')): ax.plot([O[0],K[0]],[O[1],K[1]],'-',c='#b8963e',lw=2,zorder=4);ax.add_patch(Circle(K,1.6,fc=c,ec='k',lw=0.5,zorder=6))
    P=EX['P'][i];bx=P[0];To=OUT['torso'][i];Ho=OUT['head'][i];R0=EX['R0']
    pin2=O+np.array([-28.5,0])+p['A2']*np.array([np.cos(2*th+p['f2']+np.pi/2),np.sin(2*th+p['f2']+np.pi/2)])
    ax.plot([O[0]-28.5,pin2[0]],[O[1],pin2[1]],'-',c='#b8963e',lw=2,zorder=4);ax.add_patch(Circle(pin2,1.3,fc='#9fb6cd',ec='k',lw=0.5,zorder=6))
    mids={}
    for c in M.PREF:
        arc,Q=slot_world(c,i);mids[c]=arc[len(arc)//2];ax.plot(arc[:,0],arc[:,1],'-',c='k',lw=3.4,alpha=0.30,zorder=8,solid_capstyle='round')
    def star(c0,pts,col,lw=5,al=0.75,z=7):
        for q_ in pts: ax.plot([c0[0],q_[0]],[c0[1],q_[1]],'-',c=col,lw=lw,alpha=al,zorder=z,solid_capstyle='round')
    # bar + mast (grey): yoke at K1, guides on the wall, mast slots for head and arm tails
    base=np.array([bx,-12.0]);star(base,[np.array([K1[0],-12.0]),np.array([bx-30,-12]),np.array([bx+30,-12]),mids['head'],mids['armL'],mids['armR']],'#8c8c8c',6,0.55,5)
    ax.plot([K1[0],K1[0]],[-17,-7],'k-',lw=1,zorder=6)
    # carriage (steel blue): rides on the mast, carries pelvis pivot P, horizontal yoke on the motor pinion pin
    star(P,[np.array([bx,pin2[1]])],'#6f8fb0',5,0.7,6);ax.plot([bx-13,bx+13],[pin2[1],pin2[1]],'-',c='#6f8fb0',lw=4,alpha=0.7,zorder=6)
    ax.add_patch(Circle(P,2.2,fc='w',ec='k',zorder=11))
    # torso (blue): pelvis pivot, neck, shoulders, spine slot on K2, leg slots
    pv=lambda par,k: tw(OUT[par][i],M.PIN[k])
    star(P,[EX['W'][i],pv('torso','head_t'),pv('torso','armL_t'),pv('torso','armR_t'),mids['legL'],mids['legR']],COL['torso'],5,0.6,7)
    # head bracket (red): neck pivot, mast pin, fist slots, braid pivots
    nk=pv('torso','head_t');hq=tw(Ho,[p['hQx'],p['hQy']])
    star(nk,[hq,mids['fistL'],mids['fistR'],pv('head','brL_h'),pv('head','brR_h')],COL['head'],4,0.7,8)
    # braid rocker (green): fixed pivot, slot on K3, braid slots
    star(R0,[K3,mids['braidL'],mids['braidR']],'#6e9a3a',4,0.7,6);ax.add_patch(Circle(R0,2.0,fc='w',ec='k',zorder=11))
    # children: pivot -> pin
    for c,(par,pk) in PIVOT.items():
        pvt=M.PIN[pk] if par=='world' else tw(OUT[par][i],M.PIN[pk]);k=M.PREF[c];Q=tw(OUT[c][i],[p[k+'Qx'],p[k+'Qy']])
        if c in ('head',): pvt=nk
        ax.plot([pvt[0],Q[0]],[pvt[1],Q[1]],'-',c=COL[c],lw=3,zorder=9,solid_capstyle='round')
        ax.add_patch(Circle(pvt,1.8,fc='w',ec='k',lw=0.8,zorder=10));ax.add_patch(Circle(Q,1.5,fc=COL[c],ec='k',lw=0.6,zorder=10))
    ax.set_xlim(-75,75);ax.set_ylim(-48,140);ax.set_aspect('equal');ax.axis('off')
if __name__=='__main__':
    os.makedirs('/home/claude/v4anim',exist_ok=True)
    for i in range(0,N,1):
        fig,axs=plt.subplots(1,2,figsize=(12,7.6))
        draw(axs[0],i,True);draw(axs[1],i,False)
        axs[0].set_title('с рисунком',fontsize=12);axs[1].set_title('механизм',fontsize=12)
        fig.suptitle('v4 «на пазах»: одна шестерня, 15 деталей механизма   (кадр %02d/54)'%i,fontsize=13)
        plt.tight_layout();fig.savefig('/home/claude/v4anim/f_%02d.png'%i,dpi=90);plt.close(fig)
    print('ok')
