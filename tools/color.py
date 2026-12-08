import cv2,numpy as np,json,sys
G=cv2.imread('/home/claude/work/full/full_001.png').astype(np.float32)
def fix(gname):
    s=cv2.imread('/home/claude/g/g_%s.png'%gname,cv2.IMREAD_UNCHANGED).astype(np.float32);o=json.load(open('/home/claude/g/origins.json'))[gname]
    h,w=s.shape[:2];g=G[o[1]:o[1]+h,o[0]:o[0]+w]
    m=(s[...,3]>200)&((g[...,1]-np.maximum(g[...,0],g[...,2]))<30)
    X=np.c_[s[...,:3][m],np.ones(m.sum())];Y=g[m]
    keep=np.ones(len(X),bool)
    for _ in range(4):
        A=np.linalg.lstsq(X[keep],Y[keep],rcond=None)[0];r=np.abs(X@A-Y).sum(1);keep=r<np.percentile(r,55)
    out=s.copy();out[...,:3]=(np.c_[s[...,:3].reshape(-1,3),np.ones(h*w)]@A).reshape(h,w,3)
    cv2.imwrite('/home/claude/g/g_%s_col.png'%gname,out.clip(0,255).astype(np.uint8));print(gname,'colour fit, median residual',np.median(r[keep]).round(1))
if __name__=='__main__': fix(sys.argv[1])
