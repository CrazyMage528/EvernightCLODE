import sys,json,pickle;sys.path.insert(0,'/home/claude/mech')
from v3parts import *
from modelcover import ARTB,art_body
from cover import RES,X0,Y1,WPX,HPX
from skimage.graph import route_through_array
from scipy.sparse.csgraph import minimum_spanning_tree
import cv2
MM=dict(np.load('modelmasks.npz'))
_src=open('/home/claude/mech/v3layers.py').read().split("# blockers per pin")[0]
_g={};exec(_src,_g);PINS=_g['PINS']
Z=json.load(open('v3z.json'))
STEP=0.5
FRONTSET=['torso','armLf','head','fistL','fistR','collar']
ORDERF=['torso','armLf','head','fistL','fistR','collar']
def coverset(k):
    if k in ORDERF: return ORDERF[ORDERF.index(k):]
    s_=list(FRONTSET)
    if k in ('braidL','braidR','legL','legR','armRb'): s_.append(k)
    if k=='lnkBR': s_.append('braidR')
    if k=='lnkBL': s_.append('braidL')
    return s_
def hidden(k,margin):
    pt=PARTS[k]
    cov=MM['box'].copy()
    for b in coverset(k): cov|=MM[b]
    pts=[h[1] for h in pt.holes]+[a for nm,a,b in pt.slots]+[b for nm,a,b in pt.slots]
    P=np.array(pts);x0,y0=P.min(0)-45;x1,y1=P.max(0)+45
    xs=np.arange(x0,x1,STEP);ys=np.arange(y0,y1,STEP);gx,gy=np.meshgrid(xs,ys);X=gx.ravel();Y=gy.ravel();ok=np.ones(len(X),bool)
    for i in range(N):
        x,y,a=POSE[pt.pose][i];c,s=np.cos(np.radians(a)),np.sin(np.radians(a));WX=x+c*X-s*Y;WY=y+s*X+c*Y
        u=np.round((WX-X0)/RES).astype(int);v=np.round((Y1-WY)/RES).astype(int);inb=(u>=0)&(u<WPX)&(v>=0)&(v<HPX)
        m=np.zeros(len(X),bool);m[inb]=cov[i][v[inb],u[inb]]>0;ok&=m&(WY>=-41.5)   # 2 mm base plate at y=-44..-42 + clearance
    H=ok.reshape(gx.shape).astype(np.uint8)
    k_=int(np.ceil(margin/STEP));ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k_+1,2*k_+1));F=cv2.erode(H,ker)
    return H,F,(x0,y0)
def route_part(k,margin=BARW/2+0.6):
    pt=PARTS[k];H,F,(x0,y0)=hidden(k,margin)
    nodes=[h[1] for h in pt.holes]+[(a+b)/2 for nm,a,b in pt.slots]
    if pt.extra: 
        ex=unary_union(pt.extra);nodes.append(np.array(ex.representative_point().coords[0]))
    Pm=np.array(nodes);Dm=np.linalg.norm(Pm[:,None]-Pm[None],axis=2);mst=minimum_spanning_tree(Dm).toarray()
    cost=np.where(F>0,1.0,1e4)
    # obstacles: pins that pass through this part's layer
    zk=Z.get(k,None)
    if zk is not None:
        obst=[]
        for a,b,tr,r in PINS:
            za,zb=Z.get(a,0),Z.get(b,0)
            if k in (a,b) or not (min(za,zb)<zk<max(za,zb)): continue
            rel=lpt_(pt.pose,tr);obst.append(LineString(rel).buffer(r+0.8+BARW/2,8) if len(rel)>1 else Point(*rel[0]).buffer(r+0.8+BARW/2))
        if obst:
            O=unary_union(obst);hh,ww=F.shape;gx_,gy_=np.meshgrid(x0+np.arange(ww)*STEP,y0+np.arange(hh)*STEP)
            from shapely import contains_xy
            inside=contains_xy(O,gx_.ravel(),gy_.ravel()).reshape(F.shape);cost=np.where(inside,np.maximum(cost,3e3),cost)
    toij=lambda p:(int(np.clip(round((p[1]-y0)/STEP),0,F.shape[0]-1)),int(np.clip(round((p[0]-x0)/STEP),0,F.shape[1]-1)))
    lines=[];bad=0
    for i,j in zip(*np.nonzero(mst)):
        if pt.extra and unary_union(pt.extra).buffer(-1).contains(LineString([Pm[i],Pm[j]])): continue
        path,c=route_through_array(cost,toij(Pm[i]),toij(Pm[j]),fully_connected=True,geometric=True)
        pts=np.array([(x0+jj*STEP,y0+ii*STEP) for ii,jj in path]);pts[0]=Pm[i];pts[-1]=Pm[j]
        ln=LineString(pts).simplify(0.6);lines.append(np.array(ln.coords))
        n_bad=sum(F[ii,jj]==0 for ii,jj in path);bad+=n_bad
    return lines,bad,H
if __name__=='__main__':
    R={};todo=sys.argv[1:] if len(sys.argv)>1 else ['car','hs2','vs','rock','headL','armLb','armRb','torso','head','collar','fistL','fistR','legL','legR','braidL','braidR','lnkBR','lnkFR','lnkLL','lnkLR','lnkFL','lnkBL','lnkH','rodAL','rodAR','rodK']
    for k in todo:
        lines,bad,H=route_part(k);R[k]=lines
        if k=='armLb':
            _,_,(x0,y0)=hidden(k,0.1);cn,_=cv2.findContours(H,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);big=max(cn,key=cv2.contourArea)[:,0,:];R['_hid_armLb']=Polygon(np.c_[x0+big[:,0]*STEP,y0+big[:,1]*STEP]).buffer(0)
        print('%-6s edges %d, path cells outside hidden: %d'%(k,len(lines),bad),flush=True)
    old={}
    try: old=pickle.load(open('routes.pkl','rb'))
    except Exception: pass
    old.update(R);pickle.dump(old,open('routes.pkl','wb'))
