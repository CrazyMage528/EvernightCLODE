import cv2,numpy as np,sys,json
from scipy.optimize import minimize
sys.path.insert(0,'/home/claude/gpt');import ai_fit as A;from jobs import JOBS,comp_k
def basis(U,V,deg):return np.stack([U**i*V**j for i in range(deg+1) for j in range(deg+1-i)],-1)
def poly_fit(w0,T,deg=2,work=260,reg=2.0):
    """smooth global polynomial warp chosen to maximise silhouette overlap (no local waves possible)"""
    h,wd=T.shape[:2];q=work/max(h,wd);hs,ws=int(h*q),int(wd*q)
    Tm=cv2.GaussianBlur(cv2.resize(T[...,3],(ws,hs),interpolation=cv2.INTER_AREA)/255,(0,0),2)
    Sm=cv2.resize(w0[...,3],(ws,hs),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    gx,gy=np.meshgrid(np.arange(ws,dtype=np.float32),np.arange(hs,dtype=np.float32));B=basis(gx/ws-0.5,gy/hs-0.5,deg)
    nb=B.shape[-1]
    def warp(c):
        dx=(B@c[:nb])*ws;dy=(B@c[nb:])*hs
        return cv2.GaussianBlur(cv2.remap(Sm,(gx+dx).astype(np.float32),(gy+dy).astype(np.float32),cv2.INTER_LINEAR,borderValue=0),(0,0),2)
    def loss(c):return float(((warp(c)-Tm)**2).mean())+reg*1e-4*float((c**2).sum())
    r=minimize(loss,np.zeros(2*nb),method='Powell',options=dict(maxiter=6000,xtol=1e-4,ftol=1e-7))
    c=r.x;GX,GY=np.meshgrid(np.arange(wd,dtype=np.float32),np.arange(h,dtype=np.float32));Bf=basis(GX/wd-0.5,GY/h-0.5,deg)
    px=(GX+(Bf@c[:nb])*wd).astype(np.float32);py=(GY+(Bf@c[nb:])*h).astype(np.float32)
    return cv2.remap(w0,px,py,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
def run(n,pad=0.0,deg=2):
    i,k,tp,x2=JOBS[n];S=comp_k(i,k);T=cv2.imread(tp,-1).astype(np.float32)
    if not x2: T=cv2.resize(T,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    py_,px_=int(T.shape[0]*pad),int(T.shape[1]*pad)
    if pad: T=cv2.copyMakeBorder(T,py_,py_,px_,px_,cv2.BORDER_CONSTANT,0)
    H=np.array([[1,0,px_],[0,1,py_],[0,0,1]])@np.load('H_%s.npy'%n)
    w0=cv2.warpPerspective(S,H,(T.shape[1],T.shape[0]),flags=cv2.INTER_CUBIC)
    w2=poly_fit(w0,T,deg)
    r=dict(iou_affine=round(float(A.iou(w0,T)),3),iou_poly=round(float(A.iou(w2,T)),3))
    print(n,r,flush=True);cv2.imwrite('p_%s.png'%n,w2.clip(0,255).astype(np.uint8));return r
if __name__=='__main__':
    for a in sys.argv[1:]:
        n,pad=(a.split(':')+['0'])[:2];run(n,float(pad))
