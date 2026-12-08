import sys;sys.path.insert(0,'/home/claude/art4');from common import *
im=load('/home/claude/g/g_воротник_v6.png');H,W=im.shape[:2];x0,y0,x1,y1=40,225,390,560
L=lab(im);red=np.zeros((H,W),np.uint8);red[y0:y1,x0:x1]=((L[y0:y1,x0:x1,1]>150)&(im[y0:y1,x0:x1,3]>128)).astype(np.uint8)
cnt,_=cv2.findContours(red,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);hull=cv2.convexHull(np.vstack(cnt));hm=np.zeros((H,W),np.uint8);cv2.fillPoly(hm,[hull],1)
wh=(hm>0)&(L[:,:,0]>200)&(L[:,:,1]<145)
yy,xx=np.mgrid[0:H,0:W];cx,cy=hull[:,0,0].mean(),hull[:,0,1].mean();r=np.hypot(xx-cx+60,yy-cy+60)/260.  # light from upper-left
g=np.clip(1.15-0.55*r,0.55,1.15)
Ln=L.copy();rm=red>0
Ln[:,:,0]=np.where(rm,np.clip(L[:,:,0]*0.58*g,20,255),Ln[:,:,0]);Ln[:,:,1]=np.where(rm,128+(L[:,:,1]-128)*0.82,Ln[:,:,1]);Ln[:,:,2]=np.where(rm,128+(L[:,:,2]-128)*0.75,Ln[:,:,2])
sil=np.clip(200+30*(1-r),190,236)
Ln[:,:,0]=np.where(wh,sil,Ln[:,:,0]);Ln[:,:,1]=np.where(wh,129,Ln[:,:,1]);Ln[:,:,2]=np.where(wh,124,Ln[:,:,2])
out=unlab(Ln,im)
# soften transitions slightly at mask borders
cv2.imwrite('/home/claude/art4/p4_воротник.png',out)
bg=np.full((H,W,3),(200,230,200),np.float32);a=out[:,:,3:]/255.;cv2.imwrite('chk_collar.jpg',(out[:,:,:3]*a+bg*(1-a))[150:700,0:600].astype(np.uint8))
