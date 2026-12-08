import sys;sys.path.insert(0,'/home/claude/vcollar')
from vmap import *
headimg=sys.argv[1] if len(sys.argv)>1 else PL['g_голова']['img']
HA=np.array(Image.open(headimg))[...,3]>100;H,Wd=HA.shape
CI=np.array(Image.open(PL['g_воротник']['img']));CA=CI[...,3]>100
x0,x1,y0,y1=250,760,150,800
xs,ys=np.meshgrid(np.arange(x0,x1,2),np.arange(y0,y1,2));P=np.c_[xs.ravel(),ys.ravel()].astype(float)
cnt=np.zeros(len(P))
for i in range(N):
    hp=np.round(collar_to_head_px(P,i)).astype(int);ok=(hp[:,0]>=0)&(hp[:,0]<Wd)&(hp[:,1]>=0)&(hp[:,1]<H)
    c=np.zeros(len(P),bool);c[ok]=HA[hp[ok,1],hp[ok,0]];cnt+=c
cov=(cnt/N).reshape(xs.shape)
np.save('/home/claude/vcollar/cov.npy',cov)
img=Image.open(PL['g_воротник']['img']).convert('RGBA');bg=Image.new('RGBA',img.size,(200,230,200,255));bg.alpha_composite(img);bg=np.array(bg.convert('RGB')).astype(float)
crop=bg[y0:y1,x0:x1].copy()
for yy in range(0,y1-y0,2):
    for xx in range(0,x1-x0,2):
        f=cov[yy//2,xx//2]
        col=np.array([0,160,255]) if f>=0.999 else (np.array([255,140,0]) if f>0 else None)
        if col is not None: crop[yy:yy+2,xx:xx+2]=crop[yy:yy+2,xx:xx+2]*0.55+col*0.45
Image.fromarray(crop.astype(np.uint8)).save(sys.argv[2] if len(sys.argv)>2 else '/tmp/covmap.png')
print('done')
