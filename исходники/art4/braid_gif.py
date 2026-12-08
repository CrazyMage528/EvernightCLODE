import cv2,numpy as np,sys
g=cv2.imread('/home/claude/cmpgif/g_01.png');X0,Y0,X1,Y1=20,600,430,1140;sub=g[Y0:Y1,X0:X1].copy()
s=sub.astype(int);green=(s[:,:,1]>150)&(s[:,:,2]<140)&(s[:,:,0]<140)
n,lab2,st,cen=cv2.connectedComponentsWithStats(green.astype(np.uint8))
for i in range(1,n):
    x,y,w,h,ar=st[i]
    if ar>200: print('green comp',cen[i].round(1),ar,(x,y,w,h))
L=cv2.cvtColor(sub,cv2.COLOR_BGR2LAB).astype(int)
fill=((L[:,:,1]>=133)&(L[:,:,0]>110)).astype(np.uint8)
cv2.imwrite('gl_fill.png',fill*255);cv2.imwrite('gl_sub.png',sub)
