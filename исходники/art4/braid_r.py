import cv2,numpy as np
g=cv2.imread('/home/claude/cmpgif/g_01.png');X0,Y0=690,590;sub=g[Y0:Y0+440,X0:X0+400].copy();H,W=sub.shape[:2]
s=sub.astype(int);L=cv2.cvtColor(sub,cv2.COLOR_BGR2LAB).astype(int)
green=(s[:,:,1]>150)&(s[:,:,2]<140)&(s[:,:,0]<140)
dark=L[:,:,0]<110
# background: flood from green through non-dark pixels
nd=(~dark).astype(np.uint8);n,lab,st,cen=cv2.connectedComponentsWithStats(nd)
bgl=set(np.unique(lab[green]))-{0}
bg=np.isin(lab,list(bgl))
cv2.imwrite('r_sub.png',sub);cv2.imwrite('r_bg.png',(bg*255).astype(np.uint8))
