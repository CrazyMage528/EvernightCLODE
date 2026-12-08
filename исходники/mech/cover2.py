import sys,json,cv2;sys.path.insert(0,'/home/claude/mech')
import artsil
from artsil import *
from cover import rast,RES,X0,Y0,X1,Y1,WPX,HPX,BOX,BOXG,lookup
from shapely.geometry import LineString,Point
from onedof import pin_body
# extend fist arts so the sleeve covers the elbow pin
EL={'g_рука_Л':pin_body('fistL','armL',[40.8,0]),'g_рука_П':pin_body('fistR','armR',[46.1,0])}
for n,e in EL.items():
    drv,pg=SIL[n];c=pg.centroid;lo=np.array(pg.exterior.coords) if pg.geom_type=='Polygon' else np.array(max(pg.geoms,key=lambda g:g.area).exterior.coords)
    # anchor: art point nearest to the elbow
    a=lo[np.argmin(np.linalg.norm(lo-e,axis=1))];ext=LineString([tuple(a+(np.array([c.x,c.y])-a)*0.25),tuple(e)]).buffer(6.0)
    SIL[n]=(drv,unary_union([pg,ext]).buffer(1.0).buffer(-1.0))
def sdf(mask):
    m=mask.astype(np.uint8);dout=cv2.distanceTransform(1-m,cv2.DIST_L2,5);din=cv2.distanceTransform(m,cv2.DIST_L2,5);return ((dout-din)*RES).astype(np.float32)
ARTS=list(ORDER)
def masks(names):
    out=np.zeros((N,HPX,WPX),np.uint8)
    for i in range(N):
        g=unary_union([world_sil(n,i) for n in names if n!='box']);m=rast(g)
        if 'box' in names: m|=rast(BOXG)
        out[i]=m
    return out
GROUPS={'ALL':ARTS+['box'],'HEAD':['g_голова'],'FRONT':['g_голова','g_рука_Л','g_рука_П','g_воротник'],'FISTC':['g_рука_Л','g_рука_П','g_воротник'],
        'FISTR':['g_рука_П'],'FISTL':['g_рука_Л'],'TFRONT':['p_платье_wb','линза','g_голова','g_рука_Л','g_рука_П','g_воротник','box'],
        'BRFRONT':['лист_коса_Л','лист_коса_П','накладка','p_платье_wb','линза','g_голова','g_рука_Л','g_рука_П','g_воротник','box'],
        'BRAIDS':['лист_коса_Л','лист_коса_П'],'LEGS':['лист_нога_Л','лист_нога_П'],'LENS':['линза'],'DRESS':['p_платье_wb']}
if __name__=='__main__':
    F={}
    for k,v in GROUPS.items():
        M=masks(v);F[k]=np.array([sdf(M[i]) for i in range(N)]);print(k,'done',flush=True)
    np.savez_compressed('sdf.npz',**F)
    json.dump({n:[SIL[n][0],list(SIL[n][1].exterior.coords) if SIL[n][1].geom_type=='Polygon' else None] for n in EL},open('fist_ext.json','w'))
