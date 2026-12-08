import numpy as np,cv2,sys;sys.path.insert(0,'/home/claude/p');from finish import finish
d=cv2.imread('/home/claude/g/g_платье_nocol.png',-1);lab=cv2.cvtColor(d[...,:3],cv2.COLOR_BGR2LAB).astype(np.float32)
h,w=d.shape[:2];yy,xx=np.mgrid[:h,:w]
pink=(cv2.GaussianBlur(lab[...,1],(0,0),1.5)>136)&(lab[...,0]>110)&(yy>0.6*h)
al=(d[...,3]>127)&~pink
zone=(yy>0.72*h)&(xx<0.56*w)
L=cv2.GaussianBlur(lab[...,0],(0,0),0.8)
bar=cv2.morphologyEx(((L<150)|(lab[...,1]>140)).astype(np.uint8),cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
passable=(zone&(bar==0))|((~al)&zone)
reach=((~al)&(yy>0.80*h)&(xx>60)&(xx<0.56*w)).astype(np.uint8)
for _ in range(120):
    nr=cv2.dilate(reach,np.ones((3,3),np.uint8))&passable.astype(np.uint8)
    if (nr==reach).all(): break
    reach=nr
cut=(reach>0)&al;print('removed',cut.sum())
finish('/home/claude/g/g_платье_nocol.png','/home/claude/g/g_платье_fin.png',sigma=1.2,extra_mask=(al&~cut).astype(np.uint8))
