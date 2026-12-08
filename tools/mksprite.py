import cv2,numpy as np,json,sys
X0,Y0=780,170   # fused.png origin in gif-frame-1 coords
def make(name,gname):
    ws=cv2.imread('w_%s.png'%name,cv2.IMREAD_UNCHANGED).astype(np.float32)
    a=ws[...,3]/255.;a=cv2.GaussianBlur((cv2.GaussianBlur(a,(0,0),1.2)>0.5).astype(np.float32),(0,0),0.7)
    ys,xs=np.nonzero(a>0.02);x0,x1,y0,y1=xs.min()-4,xs.max()+5,ys.min()-4,ys.max()+5
    rgb=ws[...,:3]
    out=np.dstack([rgb[y0:y1,x0:x1],a[y0:y1,x0:x1]*255]).clip(0,255).astype(np.uint8)
    cv2.imwrite('/home/claude/g/g_%s.png'%gname,out)
    o=json.load(open('/home/claude/g/origins.json'));o[gname]=[int(x0+X0),int(y0+Y0)];json.dump(o,open('/home/claude/g/origins.json','w'),ensure_ascii=False)
    print(gname,out.shape)
if __name__=='__main__': make(sys.argv[1],sys.argv[2])
