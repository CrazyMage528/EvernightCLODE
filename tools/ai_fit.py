import cv2,numpy as np,sys,json
sys.path.insert(0,'/home/claude/p');import fit as Fm
def comp(s,bg=128):
    a=s[...,3:4]/255.;return s[...,:3]*a+bg*(1-a)
def feats(s):
    a=cv2.GaussianBlur(s[...,3].astype(np.float32)/255,(0,0),2)
    ln=cv2.GaussianBlur(Fm.lines(comp(s).astype(np.uint8)),(0,0),2)*(s[...,3]>128)
    L=cv2.cvtColor(comp(s).astype(np.uint8),cv2.COLOR_BGR2LAB)[...,0].astype(np.float32)/255
    return np.dstack([a,ln*0.8,cv2.GaussianBlur(L,(0,0),2)*0.6]).astype(np.float32)
def crop(s,pad=6):
    ys,xs=np.nonzero(s[...,3]>20);x0,y0=max(xs.min()-pad,0),max(ys.min()-pad,0)
    return s[y0:ys.max()+pad,x0:xs.max()+pad],(x0,y0)
CANDS=[]
def search(S,T,flips=(False,True),angles=range(-180,180,3),srange=(0.8,1.25,9),work=300):
    """S,T float RGBA. returns 3x3 H mapping S px -> T px"""
    q=work/max(T.shape[:2]);Tq=cv2.resize(T,None,fx=q,fy=q,interpolation=cv2.INTER_AREA)
    s0=np.sqrt((T[...,3]>128).sum()/(S[...,3]>128).sum())
    Ft=feats(Tq);P=max(Tq.shape[:2]);Ft=cv2.copyMakeBorder(Ft,P//2,P//2,P//2,P//2,cv2.BORDER_CONSTANT,0)
    best=(-9,None);CANDS.clear()
    for fl in flips:
        Sf=S[:,::-1].copy() if fl else S
        for sc in np.geomspace(s0*srange[0],s0*srange[1],srange[2]):
            Ss=cv2.resize(Sf,None,fx=sc*q,fy=sc*q,interpolation=cv2.INTER_AREA);Fs=feats(Ss);h,w=Fs.shape[:2]
            for an in angles:
                M=cv2.getRotationMatrix2D((w/2,h/2),an,1.0);cr=cv2.transform(np.float32([[[0,0],[w,0],[0,h],[w,h]]]),M)[0];mn=cr.min(0);M[:,2]-=mn
                sz=tuple(np.ceil(cr.max(0)-mn).astype(int)+1)
                if sz[0]>=Ft.shape[1] or sz[1]>=Ft.shape[0]: continue
                tf=cv2.warpAffine(Fs,M,sz);tm=cv2.warpAffine((Ss[...,3]>0).astype(np.uint8),M,sz,flags=cv2.INTER_NEAREST)
                tm=cv2.dilate(tm,np.ones((9,9),np.uint8)).astype(np.float32)
                r=cv2.matchTemplate(Ft,tf,cv2.TM_CCOEFF_NORMED,mask=np.dstack([tm]*3));r[~np.isfinite(r)]=-9
                _,v,_,loc=cv2.minMaxLoc(r)
                A=np.vstack([M,[0,0,1]]);A[0,2]+=loc[0]-P//2;A[1,2]+=loc[1]-P//2
                H=np.diag([1/q,1/q,1])@A@np.diag([sc*q,sc*q,1])
                if fl: H=H@np.array([[-1,0,S.shape[1]-1],[0,1,0],[0,0,1]])
                CANDS.append((v,H,fl,sc,an))
                if v>best[0]: best=(v,H,fl,sc,an)
    print('  search score %.3f flip %s scale %.3f angle %d'%(best[0],best[2],best[3],best[4]));return best[1],best
def ecc_refine(S,T,H):
    w=cv2.warpPerspective(S,H,(T.shape[1],T.shape[0]),flags=cv2.INTER_LINEAR)
    f=lambda x:cv2.GaussianBlur(x[...,3].astype(np.float32)/255,(0,0),3)+0.5*cv2.GaussianBlur(Fm.lines(comp(x).astype(np.uint8)),(0,0),3)
    try:
        c,W=cv2.findTransformECC(f(T),f(w),np.eye(2,3,dtype=np.float32),cv2.MOTION_AFFINE,(3,200,1e-6),None,5)
        W3=np.vstack([W,[0,0,1]]);print('  ECC cc %.3f'%c);return np.linalg.inv(W3)@H
    except cv2.error: print('  ECC failed');return H
def flow_stretch(w,T,sigma=14,maxf=40,iters=3):
    """dense, strongly smoothed flow pulling warped src w onto target T (silhouette + lines)"""
    h,wd=T.shape[:2];gx,gy=np.meshgrid(np.arange(wd,dtype=np.float32),np.arange(h,dtype=np.float32))
    mx,my=gx.copy(),gy.copy();dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);dis.setFinestScale(0)
    f=lambda x:np.clip(255*(0.55*cv2.GaussianBlur(x[...,3].astype(np.float32)/255,(0,0),1.5)+0.45*Fm.lines(comp(x).astype(np.uint8))),0,255).astype(np.uint8)
    cur=w
    for it in range(iters):
        fl=dis.calc(np.ascontiguousarray(f(T)),np.ascontiguousarray(f(cur)),None)
        wt=cv2.GaussianBlur(np.maximum(T[...,3],cur[...,3]).astype(np.float32)/255,(0,0),4)+1e-3
        fx=cv2.GaussianBlur(fl[...,0]*wt,(0,0),sigma)/cv2.GaussianBlur(wt,(0,0),sigma);fy=cv2.GaussianBlur(fl[...,1]*wt,(0,0),sigma)/cv2.GaussianBlur(wt,(0,0),sigma)
        mag=np.hypot(fx,fy);k=np.minimum(1,maxf/(mag+1e-6));fx*=k;fy*=k
        nx=cv2.remap(mx,(gx+fx).astype(np.float32),(gy+fy).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        ny=cv2.remap(my,(gx+fx).astype(np.float32),(gy+fy).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        mx,my=nx,ny
        cur=cv2.remap(w,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return cur,(mx,my)
def iou(a,b):
    a=a[...,3]>128;b=b[...,3]>128;return (a&b).sum()/max((a|b).sum(),1)
def lineerr(w,T):
    lt=(Fm.lines(comp(T).astype(np.uint8))>0.35)&(T[...,3]>128);lw=(Fm.lines(comp(w).astype(np.uint8))>0.35)&(w[...,3]>128)&(T[...,3]>128)
    if lw.sum()<10 or lt.sum()<10: return None
    dt=cv2.distanceTransform((~lt).astype(np.uint8),cv2.DIST_L2,3);return round(float(np.median(dt[lw])),2),round(float(np.percentile(dt[lw],90)),2)

def best_by_lines(S,T,ntop=10):
    """re-rank distinct search candidates (flip, angle) by line agreement after ECC"""
    C=sorted(CANDS,key=lambda c:-c[0]);seen=[];out=[]
    for c in C:
        if any(c[2]==d[2] and abs(((c[4]-d[4]+180)%360)-180)<15 for d in seen): continue
        seen.append(c)
        if len(seen)>=ntop: break
    for c in seen:
        H=ecc_refine(S,T,c[1]);w=cv2.warpPerspective(S,H,(T.shape[1],T.shape[0]))
        le=lineerr(w,T);out.append(((le[0] if le else 99)+0.2*(le[1] if le else 99),H,c,iou(w,T)))
        print('   cand flip %s ang %d score %.3f iou %.3f lines %s'%(c[2],c[4],c[0],out[-1][3],le))
    out=[o for o in out if o[3]>0.9] or out
    return min(out,key=lambda o:o[0])[1]
