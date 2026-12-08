import cv2,numpy as np
k=cv2.imread('/home/claude/gpt/p3_коса_П.png',cv2.IMREAD_UNCHANGED);a=(k[:,:,3]>128).astype(np.uint8)
# holes: background components not touching border
inv=1-a;n,lab,st,cen=cv2.connectedComponentsWithStats(inv)
for i in range(1,n):
    x,y,w,h,ar=st[i]
    if x>0 and y>0 and x+w<k.shape[1] and y+h<k.shape[0] and ar>500: print('GPT hole',cen[i].round(1),ar,(x,y,w,h))
g=cv2.imread('/home/claude/cmpgif/g_01.png');sub=g[600:1020,700:1080].astype(int)
green=(sub[:,:,1]>150)&(sub[:,:,2]<130)&(sub[:,:,0]<130)
n,lab2,st,cen=cv2.connectedComponentsWithStats(green.astype(np.uint8))
for i in range(1,n):
    x,y,w,h,ar=st[i]
    if ar>300: print('GIF green comp',cen[i].round(1)+[700,600],ar,(x,y,w,h))
