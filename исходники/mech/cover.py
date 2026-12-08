import sys,json,cv2;sys.path.insert(0,'/home/claude/mech')
from artsil import *
RES=0.5;X0,Y0,X1,Y1=-110.,-80.,110.,135.;WPX=int((X1-X0)/RES);HPX=int((Y1-Y0)/RES)
BOX=(-62,-44,62,-10)
from shapely.geometry import box as _sbox
PANEL=_sbox(-42+12,-44,42-12,0).buffer(12,16).intersection(_sbox(-42,-44,42,0))   # visible back panel (Melonshu style), top at y=0
BOXG=_sbox(*BOX).union(PANEL)
def rast(geom):
    m=np.zeros((HPX,WPX),np.uint8)
    gs=getattr(geom,'geoms',[geom])
    for g in gs:
        if g.is_empty: continue
        ext=np.array(g.exterior.coords);px=np.c_[(ext[:,0]-X0)/RES,(Y1-ext[:,1])/RES]
        cv2.fillPoly(m,[np.round(px*8).astype(np.int32)],1,cv2.LINE_8,3)
        for h in g.interiors:
            hh=np.array(h.coords);px=np.c_[(hh[:,0]-X0)/RES,(Y1-hh[:,1])/RES];cv2.fillPoly(m,[np.round(px*8).astype(np.int32)],0,cv2.LINE_8,3)
    return m
def build():
    M={}
    for n in ORDER:
        M[n]=np.array([rast(world_sil(n,i)) for i in range(N)],np.uint8)
    bx=np.zeros((HPX,WPX),np.uint8);x0,y0,x1,y1=BOX;bx[int((Y1-y1)/RES):int((Y1-y0)/RES),int((x0-X0)/RES):int((x1-X0)/RES)]=1
    M['box']=np.repeat(bx[None],N,0)
    np.savez_compressed('artmasks.npz',**M)
    return M
def load_masks(): z=np.load('artmasks.npz');return {k:z[k] for k in z.files}
def dfield(mask):  # distance outside (mm), 0 inside
    return cv2.distanceTransform((1-mask).astype(np.uint8),cv2.DIST_L2,5)*RES
def lookup(F,i,P):  # F (N,H,W) distance fields; P (...,2) world
    P=np.atleast_2d(P);u=(P[:,0]-X0)/RES;v=(Y1-P[:,1])/RES;u=np.clip(u,0,WPX-1.001);v=np.clip(v,0,HPX-1.001)
    u0=u.astype(int);v0=v.astype(int);fu=u-u0;fv=v-v0;f=F[i]
    return f[v0,u0]*(1-fu)*(1-fv)+f[v0,u0+1]*fu*(1-fv)+f[v0+1,u0]*(1-fu)*fv+f[v0+1,u0+1]*fu*fv
if __name__=='__main__':
    M=build();print({k:v.shape for k,v in M.items()})
    allc=np.zeros_like(M['box'])
    for k,v in M.items(): allc|=v
    F=np.array([dfield(allc[i]) for i in range(N)],np.float32);np.save('F_all.npy',F)
    cv2.imwrite('cover0.png',allc[0]*255)
