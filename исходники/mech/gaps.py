import sys,json;sys.path.insert(0,'/home/claude/mech')
from artsil import *
import shapely
from shapely import contains_xy
# art name per body
ART={'torso':['p_платье_wb'],'head':['g_голова'],'fistL':['g_рука_Л'],'fistR':['g_рука_П'],'armL':['линза'],'armR':['накладка','g_воротник'],'braidL':['лист_коса_Л'],'braidR':['лист_коса_П'],'legL':['лист_нога_Л'],'legR':['лист_нога_П']}
def wsil(names,i,buf=0):
    g=unary_union([world_sil(n,i) for n in names]);return g.buffer(buf) if buf else g
def gap(body_art,drv,blockers,erode=2.0,dil=2.0,step=0.5):
    own=unary_union([SIL[n][1] for n in body_art]).buffer(-erode)
    x0,y0,x1,y1=own.bounds;xs,ys=np.meshgrid(np.arange(x0,x1,step),np.arange(y0,y1,step));X=xs.ravel();Y=ys.ravel()
    ok=contains_xy(own,X,Y)
    for i in range(N):
        d=D[drv][i];c,s=np.cos(np.radians(d[2])),np.sin(np.radians(d[2]));WX=d[0]+c*X-s*Y;WY=d[1]+s*X+c*Y
        bl=wsil(blockers,i,dil);ok&=~contains_xy(bl,WX,WY)
    return X[ok],Y[ok],own
from onedof import pin_body
PINF={'fistL':pin_body('fistL','armL',[40.8,0]),'fistR':pin_body('fistR','armR',[46.1,0])}
if __name__=='__main__':
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    jobs=[('fistL',['g_рука_Л'],'fistL',['g_голова','p_платье_wb']),('fistR',['g_рука_П'],'fistR',['g_голова','p_платье_wb']),
          ('fistL vs head',['g_рука_Л'],'fistL',['g_голова']),('fistR vs head',['g_рука_П'],'fistR',['g_голова']),
          ('lens vs head',['линза'],'armL',['g_голова']),('lens vs torso',['линза'],'armL',['p_платье_wb'])]
    fig,axs=plt.subplots(1,len(jobs),figsize=(5*len(jobs),5))
    for ax,(lab,art,drv,bl) in zip(axs,jobs):
        X,Y,own=gap(art,drv,bl);x,y=own.exterior.xy if own.geom_type=='Polygon' else max(own.geoms,key=lambda g:g.area).exterior.xy
        ax.plot(x,y,'k-');ax.plot(X,Y,'.',ms=1,color='r');ax.set_aspect('equal');ax.set_title('%s: %d pts'%(lab,len(X)))
        # mark elbow pin
        if 'fistL' in lab: ax.plot(*PINF['fistL'],'bo')
        if 'fistR' in lab: ax.plot(*PINF['fistR'],'bo')
        print(lab,len(X))
    plt.tight_layout();plt.savefig('gaps.png',dpi=60)
