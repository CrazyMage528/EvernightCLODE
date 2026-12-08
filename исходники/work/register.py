import cv2, numpy as np, glob, json, sys
A='/mnt/user-data/uploads/Фигурка-качалка/арт/'
fr=cv2.imread(A+'кадр_гиф_t027_фигурка.png',cv2.IMREAD_UNCHANGED)
def flat(img):
    a=img[:,:,3:4].astype(np.float32)/255
    return (img[:,:,:3].astype(np.float32)*a+ np.array([128,128,128],np.float32)*(1-a)).astype(np.uint8)
F=flat(fr); D=0.5
Fs=cv2.resize(F,None,fx=D,fy=D,interpolation=cv2.INTER_AREA)
Flab=cv2.cvtColor(Fs,cv2.COLOR_BGR2LAB)
def warp(t,s,a):
    h,w=t.shape[:2]; c=(w/2,h/2)
    M=cv2.getRotationMatrix2D(c,a,s*D)
    cos,sin=abs(M[0,0]),abs(M[0,1]); nw,nh=int(h*sin+w*cos)+2,int(h*cos+w*sin)+2
    M[0,2]+=nw/2-c[0]; M[1,2]+=nh/2-c[1]
    return cv2.warpAffine(t,M,(nw,nh),flags=cv2.INTER_AREA,borderValue=(0,0,0,0)),M
res={}
names=sys.argv[1:] or [f.split('/')[-1][7:-4] for f in sorted(glob.glob(A+'шаблон_*.png'))]
for n in names:
    t=cv2.imread(A+'шаблон_'+n+'.png',cv2.IMREAD_UNCHANGED)
    best=None
    for s in np.arange(0.7,2.3,0.05):
        for a in range(-40,41,4):
            for flip in (0,):
                tw,M=warp(t,s,a)
                if tw.shape[0]>=Fs.shape[0] or tw.shape[1]>=Fs.shape[1]: continue
                m=(tw[:,:,3]>128).astype(np.float32)
                m=cv2.erode(m,np.ones((3,3)))
                tl=cv2.cvtColor(tw[:,:,:3],cv2.COLOR_BGR2LAB)
                r=cv2.matchTemplate(Flab,tl,cv2.TM_SQDIFF,mask=cv2.merge([m,m,m]))
                r=r/ m.sum()
                mn,_,loc,_=cv2.minMaxLoc(r)
                if best is None or mn<best[0]: best=(mn,s,a,loc,tw.shape[:2],M)
    mn,s,a,loc,shp,M=best
    # centre of template in frame px (full res)
    h,w=t.shape[:2]
    cx=(loc[0]+M[0,0]*w/2+M[0,1]*h/2+M[0,2])/D; cy=(loc[1]+M[1,0]*w/2+M[1,1]*h/2+M[1,2])/D
    res[n]=dict(err=float(mn),scale=float(s),angle=float(a),cx=float(cx),cy=float(cy))
    print(n,res[n],flush=True)
json.dump(res,open('/home/claude/work/reg.json','w'),ensure_ascii=False,indent=1)
