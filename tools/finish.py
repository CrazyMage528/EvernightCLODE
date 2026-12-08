import cv2,numpy as np,sys
def finish(inp,out,sigma=1.4,band=2,min_frac=0.02,hole_frac=0.003,extra_mask=None,report=True):
    """clean cut-out edge: drop specks, fill pin-holes, smooth contour, pull colours of the outer band from inside (no halo), soft 1px edge"""
    s=cv2.imread(inp,cv2.IMREAD_UNCHANGED).astype(np.float32);h,w=s.shape[:2]
    m=(s[...,3]>127).astype(np.uint8)
    if extra_mask is not None: m&=extra_mask.astype(np.uint8)
    n,lb,st,_=cv2.connectedComponentsWithStats(m,connectivity=8);big=st[1:,4].max()
    keep=np.zeros_like(m);ns=0
    for k in range(1,n):
        if st[k,4]>=min_frac*big: keep[lb==k]=1
        else: ns+=1
    inv=1-keep;n2,lb2,st2,_=cv2.connectedComponentsWithStats(inv,connectivity=4);nh=0
    for k in range(1,n2):
        x,y,ww,hh,a=st2[k]
        if x>0 and y>0 and x+ww<w and y+hh<h and a<hole_frac*keep.sum(): keep[lb2==k]=1;nh+=1
    sm=cv2.GaussianBlur(keep.astype(np.float32),(0,0),sigma)
    m2=(sm>0.5).astype(np.uint8)
    # colour decontamination: outer band takes colours propagated from the interior
    inner=cv2.erode(m2,np.ones((2*band+1,2*band+1),np.uint8))
    rgb=s[...,:3].clip(0,255).astype(np.uint8)
    fixmask=((1-inner)).astype(np.uint8)
    rgb2=cv2.inpaint(np.where(inner[...,None]>0,rgb,0).astype(np.uint8),fixmask,band+2,cv2.INPAINT_TELEA)
    # keep original colours where they are darker than the inpainted (dark outline at the edge is real art)
    o=rgb.astype(np.float32);i2=rgb2.astype(np.float32)
    ring=(m2>0)&(inner==0);Lo=o.sum(-1);Li=i2.sum(-1)
    use=ring&(Lo>Li+30)   # brighter-than-inside rim pixels = paper/background halo
    o[use]=i2[use];o[m2==0]=i2[m2==0]
    a=np.clip((sm-0.5)*2.2+0.5,0,1)  # ~1px soft edge
    a[m2==0]=np.minimum(a[m2==0],0.45)
    res=np.dstack([o,a*255]).clip(0,255).astype(np.uint8)
    cv2.imwrite(out,res)
    if report: print(out.split('/')[-1],'specks removed',ns,'pin-holes filled',nh,'halo px fixed',int(use.sum()))
    return res
if __name__=='__main__': finish(sys.argv[1],sys.argv[2])
