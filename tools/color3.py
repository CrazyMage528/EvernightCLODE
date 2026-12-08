import cv2,numpy as np
# per-channel levels: sheet-photo colours -> clean-art colours of the gif (fist dark / sleeve white)
DG=np.array([46,28,63.]);WG=np.array([252,250,252.])
def levels(src):
    s=cv2.imread('/home/claude/g/g_%s.png'%src,-1).astype(np.float32);m=s[...,3]>200;p=s[...,:3][m];L=p.sum(1)
    return np.median(p[L<np.percentile(L,10)],0),np.median(p[L>np.percentile(L,85)],0)
def fix(gname,src):
    ds,ws=levels(src);s=cv2.imread('/home/claude/g/g_%s.png'%gname,-1).astype(np.float32)
    s[...,:3]=DG+(s[...,:3]-ds)*(WG-DG)/(ws-ds);cv2.imwrite('/home/claude/g/g_%s_col.png'%gname,s.clip(0,255).astype(np.uint8));print(gname,'via',src,ds.round(),ws.round())
for g,src in (('рука_Л','рука_Л'),('рука_П','рука_П'),('линза','рука_Л'),('накладка','рука_П')): fix(g,src)
