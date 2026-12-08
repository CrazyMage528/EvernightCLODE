import cv2,numpy as np,json,sys
sift=cv2.SIFT_create(12000)
MAXF=12.0
def gray(i): return cv2.cvtColor(i[...,:3].astype(np.uint8),cv2.COLOR_BGR2GRAY)
def lines(img):
    """dark-ink map, contrast normalised (for alignment & error)"""
    L=cv2.cvtColor(img[...,:3].astype(np.uint8),cv2.COLOR_BGR2LAB)[...,0].astype(np.float32)
    bg=cv2.morphologyEx(L,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    return np.clip((bg-L)/60,0,1)
def featL(img):
    L=cv2.cvtColor(img[...,:3].clip(0,255).astype(np.uint8),cv2.COLOR_BGR2LAB)[...,0].astype(np.float32)
    return cv2.GaussianBlur(L,(0,0),2)
def feat3(img):
    lab=cv2.cvtColor(img[...,:3].clip(0,255).astype(np.uint8),cv2.COLOR_BGR2LAB).astype(np.float32)
    ln=cv2.GaussianBlur(lines(img),(0,0),2.5)*160
    return np.dstack([cv2.GaussianBlur(lab[...,0],(0,0),2),ln,cv2.GaussianBlur(lab[...,1],(0,0),2)*2]).astype(np.float32)
def sheet_rect():
    '''polar part of head Jacobian: rectifies sheet perspective foreshortening (area-normalised)'''
    Hm=np.load('/home/claude/p/Hm_head.npy');p=np.array([340.,245.]);e=1e-2
    f=lambda q:(Hm@np.r_[q,1])[:2]/(Hm@np.r_[q,1])[2]
    J=np.array([(f(p+[e,0])-f(p-[e,0]))/(2*e),(f(p+[0,e])-f(p-[0,e]))/(2*e)]).T
    w,V=np.linalg.eigh(J.T@J);P=V@np.diag(np.sqrt(w))@V.T;return P/np.sqrt(np.linalg.det(P))
def search_init(S,T,tmask=None,scales=None,angles=range(-180,180,5),sub=None,rect=True,flip=False):
    if rect:
        P=sheet_rect();h,w=S.shape[:2];cor=np.float32([[0,0],[w,0],[0,h],[w,h]])@P.T;mn=cor.min(0)
        Pa=np.vstack([np.hstack([P,-mn[:,None]]),[0,0,1]]);sz=tuple(np.ceil(cor.max(0)-mn).astype(int)+1)
        if flip: Pa=np.array([[-1,0,sz[0]-1],[0,1,0],[0,0,1]])@Pa
        Sr=cv2.warpAffine(S,Pa[:2],sz,flags=cv2.INTER_CUBIC)
        if sub is not None:
            c2=cv2.transform(np.float32([[[sub[0],sub[1]],[sub[2],sub[1]],[sub[0],sub[3]],[sub[2],sub[3]]]]),Pa[:2])[0];sub=[*c2.min(0),*c2.max(0)];sub=[int(v) for v in sub]
        return search_init(Sr,T,tmask,scales,angles,sub,rect=False)@Pa
    '''brute-force similarity search on blurred lightness (masked NCC), then ECC homography refine'''
    q=0.5;Sf=feat3(S);Tf=feat3(T);sm=cv2.dilate((S[...,3]>128).astype(np.uint8),np.ones((7,7),np.uint8))
    if sub is not None: z=np.zeros_like(sm);x0,y0,x1,y1=sub;z[y0:y1,x0:x1]=1;sm=sm*z
    Ts=cv2.resize(Tf,None,fx=q,fy=q,interpolation=cv2.INTER_AREA)
    h,w=Sf.shape[:2];c=(w/2,h/2);best=(-2,None)
    if scales is None: scales=np.geomspace(0.6,1.8,16)
    for sc in scales:
        for an in angles:
            M=cv2.getRotationMatrix2D(c,an,sc*q);cor=cv2.transform(np.float32([[[0,0],[w,0],[0,h],[w,h]]]),M)[0]
            mn=cor.min(0);M[:,2]-=mn;sz=tuple(np.ceil(cor.max(0)-mn).astype(int)+1)
            if sz[0]>=Ts.shape[1] or sz[1]>=Ts.shape[0]: continue
            ti=cv2.warpAffine(Sf,M,sz);tm=cv2.warpAffine(sm,M,sz,flags=cv2.INTER_NEAREST)
            if tm.sum()<50: continue
            r=cv2.matchTemplate(Ts,ti,cv2.TM_CCOEFF_NORMED,mask=np.dstack([tm]*3).astype(np.float32));r[~np.isfinite(r)]=-2
            _,v,_,loc=cv2.minMaxLoc(r)
            if v>best[0]:
                A=np.vstack([M,[0,0,1]]);A[0,2]+=loc[0];A[1,2]+=loc[1];best=(v,np.diag([1/q,1/q,1])@A,sc,an)
    v,A,sc,an=best;print('  search init ncc %.3f scale %.2f angle %d'%(v,sc,an))
    # ECC refine (affine) template=sheet(masked), input=target; reject if it turns strongly anisotropic
    Wp=A
    try:
        c,W2=cv2.findTransformECCWithMask(featL(S),featL(T),sm,np.ones(T.shape[:2],np.uint8),A[:2].astype(np.float32),cv2.MOTION_AFFINE,(3,300,1e-6),5)
        sv=np.linalg.svd(W2[:,:2],compute_uv=False)
        print('  ECC affine cc %.3f singular values %s'%(c,np.round(sv,2)))
        if sv[0]/sv[1]<1.25: Wp=np.vstack([W2,[0,0,1]])
        else: print('  ECC rejected (anisotropic), keep similarity')
    except cv2.error as e: print('  ECC failed, keep similarity')
    return Wp.astype(np.float64)
def fit(name,target,tmask=None,smooth=18,iters=3,init=None):
    S=cv2.imread('s_%s.png'%name,cv2.IMREAD_UNCHANGED).astype(np.float32);sm=(S[...,3]>128).astype(np.uint8)
    T=target.astype(np.float32);H,W=T.shape[:2]
    k1,d1=sift.detectAndCompute(gray(S),sm*255);k2,d2=sift.detectAndCompute(gray(T),tmask)
    ms=cv2.BFMatcher().knnMatch(d1,d2,k=2);good=[p for p,q in ms if p.distance<0.75*q.distance]
    Hm=None;ni=0
    if len(good)>=8:
        s=np.float32([k1[p.queryIdx].pt for p in good]);d=np.float32([k2[p.trainIdx].pt for p in good])
        Hm,inl=cv2.findHomography(s,d,cv2.RANSAC,4.0);ni=int(inl.sum()) if Hm is not None else 0
    print(name,'SIFT matches',len(good),'inliers',ni)
    if init is not None and 'Hfile' in init: Hm=np.load(init['Hfile']);print('  init from',init['Hfile'])
    elif init is not None: Hm=search_init(S,T,tmask,**init)
    elif ni<20: Hm=search_init(S,T,tmask)
    # backward map: target pixel -> sheet pixel
    gx,gy=np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32))
    P=cv2.perspectiveTransform(np.dstack([gx,gy]).reshape(-1,1,2),np.linalg.inv(Hm)).reshape(H,W,2).astype(np.float32)
    mx,my=P[...,0].copy(),P[...,1].copy()
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);dis.setFinestScale(0)
    Lt=(lines(T)*255).astype(np.uint8)
    for it in range(iters):
        ws=cv2.remap(S,mx,my,cv2.INTER_LINEAR,borderValue=0);wm=ws[...,3]>128
        Ls=(lines(ws)*255).astype(np.uint8)
        fl=dis.calc(np.ascontiguousarray(Lt),np.ascontiguousarray(Ls),None)   # target -> warped sheet
        w=cv2.GaussianBlur(cv2.dilate(wm.astype(np.uint8),np.ones((15,15),np.uint8)).astype(np.float32),(0,0),smooth)+1e-3
        fl=np.dstack([cv2.GaussianBlur(fl[...,c]*w,(0,0),smooth)/cv2.GaussianBlur(w,(0,0),smooth) for c in range(2)])
        mag=np.hypot(fl[...,0],fl[...,1]);fl*=np.minimum(1,MAXF/(mag+1e-6))[...,None]
        mx2=cv2.remap(mx,gx+fl[...,0],gy+fl[...,1],cv2.INTER_LINEAR);my2=cv2.remap(my,gx+fl[...,0],gy+fl[...,1],cv2.INTER_LINEAR)
        mx,my=mx2,my2
    ws=cv2.remap(S,mx,my,cv2.INTER_CUBIC,borderValue=0)
    return ws,(mx,my),Hm
def report(ws,T,region=None):
    a=ws[...,3]>128 if region is None else region
    ls=lines(ws)>0.35;lt=lines(T)>0.35
    dt=cv2.distanceTransform((~lt).astype(np.uint8),cv2.DIST_L2,3);ds=cv2.distanceTransform((~ls).astype(np.uint8),cv2.DIST_L2,3)
    inner=cv2.erode(a.astype(np.uint8),np.ones((9,9),np.uint8))>0
    e1=dt[ls&inner];e2=ds[lt&inner]
    return float(np.median(e1)),float(np.percentile(e1,90)),float(np.median(e2)),float(np.percentile(e2,90))

def report2(ws,T):
    """region & outline agreement: median |dL| inside, outline->target-edge distance median/p90 (px)"""
    a=(ws[...,3]>128).astype(np.uint8);inner=cv2.erode(a,np.ones((11,11),np.uint8))>0
    Ls=featL(ws);Lt=featL(T);dL=np.abs(Ls-Lt)[inner]
    ed=cv2.Canny(cv2.GaussianBlur(T[...,:3].clip(0,255).astype(np.uint8),(0,0),1.5),30,80)
    dt=cv2.distanceTransform((ed==0).astype(np.uint8),cv2.DIST_L2,3)
    cs,_=cv2.findContours(a,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);pts=np.vstack([c[:,0] for c in cs])
    db=dt[pts[:,1],pts[:,0]]
    return dict(dL_med=round(float(np.median(dL)),1),dL_p90=round(float(np.percentile(dL,90)),1),edge_med=round(float(np.median(db)),2),edge_p90=round(float(np.percentile(db,90)),2),edge_ok=round(float((db<=3).mean()),3))
