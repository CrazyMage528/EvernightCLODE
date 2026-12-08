import cv2,numpy as np
def load(p): im=cv2.imread(p,cv2.IMREAD_UNCHANGED);assert im.shape[2]==4;return im
def lab(im): return cv2.cvtColor(im[:,:,:3],cv2.COLOR_BGR2LAB).astype(np.float32)
def unlab(L,im): out=im.copy();out[:,:,:3]=cv2.cvtColor(np.clip(L,0,255).astype(np.uint8),cv2.COLOR_LAB2BGR);return out
def pastel(im,mask=None,k=0.38,ka=0.4,db=2.0,a0=136,aw=10):
    L=lab(im);w=np.clip((L[:,:,1]-a0)/aw,0,1)*(L[:,:,0]>110)*(im[:,:,3]>0)
    if mask is not None: w=w*mask
    L[:,:,0]=L[:,:,0]+(255-L[:,:,0])*k*w;L[:,:,1]=128+(L[:,:,1]-128)*(1-ka*w);L[:,:,2]=L[:,:,2]-db*w
    return unlab(L,im)
def roi_mask(shape,boxes):
    m=np.zeros(shape[:2],np.float32)
    for x0,y0,x1,y1 in boxes: m[y0:y1,x0:x1]=1
    return m
def aa_draw(shape,fn,ss=4):
    # draw on supersampled canvas, return float mask in [0,1]
    H,W=shape[:2];c=np.zeros((H*ss,W*ss),np.uint8);fn(c,ss);return cv2.resize(c,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32)/255
def over(im,mask,color):
    out=im.astype(np.float32);m=mask[:,:,None];out[:,:,:3]=out[:,:,:3]*(1-m)+np.array(color,np.float32)*m;out[:,:,3]=np.maximum(out[:,:,3],mask*255);return np.clip(out,0,255).astype(np.uint8)
