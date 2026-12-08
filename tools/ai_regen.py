import sys,cv2,numpy as np,json;sys.path.insert(0,'/home/claude/gpt');import ai_fit as A;from jobs import *
def gentle(w,T,sigma=30,maxf=20,iters=3):
    h,wd=T.shape[:2];gx,gy=np.meshgrid(np.arange(wd,dtype=np.float32),np.arange(h,dtype=np.float32))
    mx,my=gx.copy(),gy.copy();dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM);dis.setFinestScale(0)
    f=lambda x:(255*cv2.GaussianBlur(x[...,3].astype(np.float32)/255,(0,0),2)).astype(np.uint8)
    cur=w
    for it in range(iters):
        fl=dis.calc(np.ascontiguousarray(f(T)),np.ascontiguousarray(f(cur)),None)
        band=cv2.GaussianBlur(np.abs(cv2.Laplacian(cv2.GaussianBlur(np.maximum(T[...,3],cur[...,3]).astype(np.float32)/255,(0,0),3),cv2.CV_32F))*50,(0,0),3)+1e-3
        fx=cv2.GaussianBlur(fl[...,0]*band,(0,0),sigma)/cv2.GaussianBlur(band,(0,0),sigma);fy=cv2.GaussianBlur(fl[...,1]*band,(0,0),sigma)/cv2.GaussianBlur(band,(0,0),sigma)
        mag=np.hypot(fx,fy);k=np.minimum(1,maxf/(mag+1e-6));fx*=k;fy*=k
        mx,my=[cv2.remap(m,(gx+fx).astype(np.float32),(gy+fy).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) for m in (mx,my)]
        cur=cv2.remap(w,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    return cur
if __name__=='__main__':
  R={}
  for n in sys.argv[1].split(','):
      i,k,tp,x2=JOBS[n];S=comp_k(i,k);T=cv2.imread(tp,-1).astype(np.float32)
      if not x2: T=cv2.resize(T,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
      H=np.load('H_%s.npy'%n);w0=cv2.warpPerspective(S,H,(T.shape[1],T.shape[0]),flags=cv2.INTER_CUBIC)
      w1=gentle(w0,T)
      R[n]=dict(iou_affine=round(float(A.iou(w0,T)),3),iou_final=round(float(A.iou(w1,T)),3),lines=A.lineerr(w1,T))
      print(n,R[n]);cv2.imwrite('w_%s.png'%n,w1.clip(0,255).astype(np.uint8))
  json.dump(R,open('regen_%d.json'%abs(hash(sys.argv[1])%1000),'w'),ensure_ascii=False)
  