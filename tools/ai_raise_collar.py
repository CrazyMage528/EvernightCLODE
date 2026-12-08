import cv2,numpy as np,sys
D=float(sys.argv[1]) if len(sys.argv)>1 else 150;SX=float(sys.argv[2]) if len(sys.argv)>2 else 1.12
s=cv2.imread('/home/claude/g/g_воротник_v3.png',-1).astype(np.float32);h,w=s.shape[:2]
L=cv2.cvtColor(s[...,:3].astype(np.uint8),cv2.COLOR_BGR2LAB).astype(np.float32)
white=((L[...,0]>200)&(np.abs(L[...,1]-128)<12)&(s[...,3]>200)).astype(np.uint8)
n,lb,st,cen=cv2.connectedComponentsWithStats(white);U=np.zeros((h,w),np.uint8)
for k in range(1,n):
    if st[k,4]>300 and 320<cen[k,0]<690 and 300<cen[k,1]<560: U[lb==k]=1
sil=cv2.morphologyEx(U,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31)))
lay=cv2.dilate(sil,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))&(s[...,3]>10).astype(np.uint8)
lay[L[...,1]>150]=0
ys,xs=np.nonzero(lay);bx=(xs.min()+xs.max())/2;by=ys.max();H=by-ys.min();SY=(H+D)/H;print('layer bbox',xs.min(),xs.max(),ys.min(),by,'SY',round(SY,2))
M=np.array([[SX,0,bx-SX*bx],[0,SY,by-SY*by]],np.float32)
layer=np.dstack([s[...,:3],s[...,3]*lay]);ls=cv2.warpAffine(layer,M,(w,h),flags=cv2.INTER_CUBIC)
out=s.copy();a=ls[...,3:]/255;out[...,:3]=s[...,:3]*(1-a)+ls[...,:3]*a;out[...,3]=np.maximum(s[...,3],ls[...,3])
Y=np.mgrid[0:h,0:w][0];front=(s[...,3]>10)&(cv2.dilate(lay,np.ones((41,41),np.uint8))==0)&(Y<by+2)&((L[...,1]>150)|(L[...,0]<120))
front|=(L[...,1]>150)&(s[...,3]>10)   # flower (red) and dark lapels stay in front
out[front]=s[front]
cv2.imwrite('/home/claude/g/g_воротник_v3_up.png',out.clip(0,255).astype(np.uint8))
c=(out[...,:3]*(out[...,3:]/255)+np.array([60,40,40])*(1-out[...,3:]/255)).astype(np.uint8);cv2.imwrite('v3_up.jpg',cv2.resize(c[100:800],None,fx=0.6,fy=0.6))
