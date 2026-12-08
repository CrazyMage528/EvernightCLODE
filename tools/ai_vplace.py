import json,numpy as np,cv2,sys,io,contextlib
sys.path.insert(0,'/home/claude/p');import shoulder as S
sys.path.insert(0,'/home/claude/gpt');import ai_fit as A
def f3(s):
    L=cv2.cvtColor(A.comp(s).astype(np.uint8),cv2.COLOR_BGR2LAB).astype(np.float32)
    return np.dstack([cv2.GaussianBlur(L[...,0],(0,0),2)/255,cv2.GaussianBlur(A.Fm.lines(A.comp(s).astype(np.uint8)),(0,0),2),cv2.GaussianBlur(L[...,1],(0,0),2)/255*2]).astype(np.float32)
A.feats=f3
def frame(i):
    g=np.zeros((720,1280,3),np.uint8);g[80:600,395:915]=cv2.imread('/home/claude/vref/v%02d.png'%i);return g
def place(spr,driver,frames,region,scale_st,ang_vis,up=3,srel=(0.75,1.3,9),arange=35,astep=3,topfrac=1.0):
    """spr RGBA float; scale_st = expected st px per sprite px; ang_vis expected visual angle (deg)"""
    x0,y0,x1,y1=region;res=[]
    for i in frames:
        G=cv2.resize(frame(i)[y0:y1,x0:x1],None,fx=up,fy=up,interpolation=cv2.INTER_CUBIC).astype(np.float32)
        G=np.dstack([G,np.full(G.shape[:2],255,np.float32)])
        s0=np.sqrt((G[...,3]>128).sum()/(spr[...,3]>128).sum());want=scale_st*up
        cv_ang=ang_vis  # cv2 getRotationMatrix2D angle is visual CCW
        with contextlib.redirect_stdout(io.StringIO()):
            sp=spr[:int(spr.shape[0]*topfrac)]
            H,b=A.search(sp,G,flips=(False,),angles=range(int(cv_ang-arange),int(cv_ang+arange)+1,astep),srange=(want*srel[0]/s0,want*srel[1]/s0,srel[2]),work=360)
        Hs=np.array([[1/up,0,x0],[0,1/up,y0],[0,0,1]])@H
        h,w=spr.shape[:2];c=(Hs@[w/2,h/2,1])[:2];sc=np.sqrt(abs(np.linalg.det(Hs[:2,:2])));ang=-np.degrees(np.arctan2(Hs[1,0],Hs[0,0]))
        X,Y,a=S.D[driver][i];dd=S.Rimg(a).T@(c-[X,Y]);res.append([dd[0],dd[1],((ang-a+180)%360)-180,np.log(sc),b[0]])
        print(i,np.round(res[-1],3),flush=True)
    R=np.array(res);m=np.median(R[:,:4],0);k=(np.abs(R[:,0]-m[0])<6)&(np.abs(R[:,1]-m[1])<6)&(np.abs(R[:,2]-m[2])<6)
    p=np.median(R[k,:4],0);print('consistent',k.sum(),'/',len(R),'spread',R[k,:3].std(0).round(2),'p',p.round(3))
    return [*p[:3].tolist(),float(p[3]),float(p[3])],R
