import sys,json,numpy as np,cv2
sys.path.insert(0,'/home/claude/p');import fit as Fm
D={k:np.array(v) for k,v in json.load(open('/home/claude/v2/drivers.json')).items()}
def Rimg(a):a=np.radians(a);return np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
BASE=0.192   # sprite px -> st px for sheet-derived sprites
def make_rect_sprite(name,gname,k=0.405/BASE):
    S=cv2.imread('s_%s.png'%name,cv2.IMREAD_UNCHANGED).astype(np.float32);P=Fm.sheet_rect()*k
    h,w=S.shape[:2];cor=np.float32([[0,0],[w,0],[0,h],[w,h]])@P.T;mn=cor.min(0)-4
    A=np.hstack([P,-mn[:,None]]);sz=tuple(np.ceil(cor.max(0)-mn+4).astype(int))
    o=cv2.warpAffine(S,A,sz,flags=cv2.INTER_CUBIC)
    a=o[...,3]/255;a=cv2.GaussianBlur((a>0.5).astype(np.float32),(0,0),0.8);o[...,3]=a*255
    cv2.imwrite('/home/claude/g/g_%s.png'%gname,o.clip(0,255).astype(np.uint8));print(gname,o.shape)
def warp(spr,driver,p,i,shape):
    h,w=spr.shape[:2];cx,cy,a=D[driver][i];c=np.array([cx,cy])+Rimg(a)@np.array(p[:2]);s=np.exp(p[3])
    R=s*Rimg(p[2]+a);M=np.hstack([R,(c-R@[w/2,h/2])[:,None]])
    return cv2.warpAffine(spr,M,(shape[1],shape[0]),flags=cv2.INTER_LINEAR)
