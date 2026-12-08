import cv2,numpy as np,sys
def metrics(path,x2=False):
    s=cv2.imread(path,-1)
    if x2: s=cv2.resize(s,None,fx=0.5,fy=0.5,interpolation=cv2.INTER_AREA)
    m=(s[...,3]>127).astype(np.uint8)
    n,lb,st,_=cv2.connectedComponentsWithStats(m);big=st[1:,4].max();specks=int((st[1:,4]<0.02*big).sum())
    faint=int(((s[...,3]>10)&(s[...,3]<128)&(cv2.dilate(m,np.ones((5,5),np.uint8))==0)).sum())
    per=lambda mm:sum(cv2.arcLength(c,True) for c in cv2.findContours(mm,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE)[0])
    sm=(cv2.GaussianBlur(m.astype(np.float32),(0,0),3)>0.5).astype(np.uint8)
    rough=per(m)/max(per(sm),1)
    return dict(specks=specks,faint_px=faint,roughness=round(rough,3))
if __name__=='__main__':
    for p in sys.argv[1:]: print(p.split('/')[-1],metrics(p,'_ai' in p or 'x2' in p))
