import cv2,numpy as np,sys
sys.path.insert(0,'/home/claude/p');import fit as Fm
def chamfer_init(S,T,sub,scales,angles,flip=False,q=0.5):
    P=Fm.sheet_rect();h,w=S.shape[:2];cor=np.float32([[0,0],[w,0],[0,h],[w,h]])@P.T;mn=cor.min(0)
    Pa=np.vstack([np.hstack([P,-mn[:,None]]),[0,0,1]]);sz=tuple(np.ceil(cor.max(0)-mn).astype(int)+1)
    if flip: Pa=np.array([[-1,0,sz[0]-1],[0,1,0],[0,0,1]])@Pa
    Sr=cv2.warpAffine(S,Pa[:2],sz,flags=cv2.INTER_CUBIC)
    sm=np.zeros(S.shape[:2],np.uint8);sm[sub[1]:sub[3],sub[0]:sub[2]]=1;sm=cv2.warpAffine(sm,Pa[:2],sz,flags=cv2.INTER_NEAREST)
    Ls=((Fm.lines(Sr)>0.35)&(sm>0)&(Sr[...,3]>60)).astype(np.float32)
    ys,xs=np.nonzero(Ls);x0,y0=xs.min()-3,ys.min()-3;Ls=Ls[y0:ys.max()+4,x0:xs.max()+4];Pa=np.array([[1,0,-x0],[0,1,-y0],[0,0,1]])@Pa
    Lt=(Fm.lines(T)>0.35).astype(np.uint8);Lt=cv2.resize(Lt,None,fx=q,fy=q,interpolation=cv2.INTER_NEAREST)
    DT=np.minimum(cv2.distanceTransform(1-Lt,cv2.DIST_L2,3),15).astype(np.float32)
    best=(1e9,None);hh,ww=Ls.shape;c=(ww/2,hh/2)
    for sc in scales:
        for an in angles:
            M=cv2.getRotationMatrix2D(c,an,sc*q);cr=cv2.transform(np.float32([[[0,0],[ww,0],[0,hh],[ww,hh]]]),M)[0];m2=cr.min(0);M[:,2]-=m2
            s2=tuple(np.ceil(cr.max(0)-m2).astype(int)+1)
            if s2[0]>=DT.shape[1] or s2[1]>=DT.shape[0]: continue
            tl=(cv2.warpAffine(Ls,M,s2)>0.3).astype(np.float32);n=tl.sum()
            if n<30: continue
            r=cv2.matchTemplate(DT,tl,cv2.TM_CCORR)/n
            v,_,loc,_=cv2.minMaxLoc(r)
            if v<best[0]:
                A=np.vstack([M,[0,0,1]]);A[0,2]+=loc[0];A[1,2]+=loc[1];best=(v,np.diag([1/q,1/q,1])@A,sc,an)
    v,A,sc,an=best;print('chamfer %.2f px(@q) scale %.2f angle %d flip %s'%(v,sc,an,flip));return A@Pa,v
