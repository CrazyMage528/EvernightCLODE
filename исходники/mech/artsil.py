import sys,json,cv2;sys.path.insert(0,'/home/claude/mech');from load import *
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely import affinity
K=0.347
P=json.load(open('/home/claude/v2/final_gpt4.json'))
SIL={}
for n in P['order']:
    f=P['parts'][n]
    if f.get('hidden'): continue
    p=f['p'];k=0.5 if f['x2'] else 1.0;sx=float(np.exp(p[3]))*K*k;sy=float(np.exp(p[4]))*K*k
    im=cv2.imread(f['img'],cv2.IMREAD_UNCHANGED);h,w=im.shape[:2];a=(im[:,:,3]>100).astype(np.uint8)
    cnts,_=cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    polys=[]
    for c in cnts:
        if cv2.contourArea(c)<200: continue
        c=cv2.approxPolyDP(c,2.0,True)[:,0,:].astype(float)
        fx=-1 if f['flip'] else 1
        u=fx*sx*(c[:,0]-w/2);v=-sy*(c[:,1]-h/2);ang=np.radians(p[2]);cb=np.array([p[0]*K,-p[1]*K])
        pts=np.c_[cb[0]+np.cos(ang)*u-np.sin(ang)*v,cb[1]+np.sin(ang)*u+np.cos(ang)*v]
        pg=Polygon(pts).buffer(0)
        if pg.area>1: polys.append(pg)
    SIL[n]=(f['driver'],unary_union(polys))
ORDER=[n for n in P['order'] if n in SIL]
def world_sil(n,i):
    drv,pg=SIL[n];d=D[drv][i];g=affinity.rotate(pg,d[2],origin=(0,0));return affinity.translate(g,d[0],d[1])
if __name__=='__main__':
    for n in ORDER: print(n,SIL[n][0],round(SIL[n][1].area,1),[round(x,1) for x in SIL[n][1].bounds])
