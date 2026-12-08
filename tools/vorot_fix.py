import cv2,numpy as np
M=np.load('/tmp/vorot_scr_M.npy');red=np.load('/tmp/vorot_red.npy')
t=cv2.imread('/home/claude/g/g_воротник.png',-1);h,w=t.shape[:2]
r=cv2.warpAffine(red.astype(np.uint8)*255,cv2.invertAffineTransform(M),(w,h))>60
from skimage.morphology import skeletonize
sk=skeletonize(cv2.dilate(r.astype(np.uint8),np.ones((3,3),np.uint8))>0).astype(np.uint8)
ends=np.argwhere((cv2.filter2D(sk,-1,np.ones((3,3)))*sk)==2)
rr=r.astype(np.uint8)
for i in range(len(ends)):
    for j in range(i+1,len(ends)):
        d=np.hypot(*(ends[i]-ends[j]))
        if 8<d<40 and ends[i][0]>80 and ends[j][0]>80: cv2.line(rr,tuple(int(v) for v in ends[i][::-1]),tuple(int(v) for v in ends[j][::-1]),1,3);print('bridge',ends[i],ends[j])
r=rr>0
bar=cv2.dilate(r.astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
cv2.line(bar,(70,52),(70,0),1,7);cv2.line(bar,(39,67),(0,67),1,7);cv2.line(bar,(283,62),(283,0),1,7)
ff=bar.copy();mk=np.zeros((h+2,w+2),np.uint8);cv2.floodFill(ff,mk,(130,200),2)
reg=(ff==2);R=reg|((bar>0)&cv2.dilate(reg.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool))
# keep the red line's centre: region + inner half of the line
dt=cv2.distanceTransform((~reg).astype(np.uint8),cv2.DIST_L2,3);R=reg|(dt<=2.5)
print('area frac',reg.mean().round(3),R[300,10],R[300,290])
np.save('/tmp/vorot_R.npy',R)
v=t[...,:3].copy();v[~R]=(v[~R]*0.25).astype(np.uint8);v[t[...,3]<128]=(60,40,40);cv2.imwrite('vorot_reg.jpg',cv2.resize(v,None,fx=1.5,fy=1.5))
