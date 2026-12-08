import sys;sys.path.insert(0,'/home/claude/vcollar')
from vmap import *
from PIL import ImageDraw
from shapely.geometry import Polygon,MultiPoint
from shapely.ops import unary_union
OX,OY=250,150
DEPTH=int(sys.argv[1]) if len(sys.argv)>1 else 300     # V bottom (crop y)
TL=(105,122);TR=(388,116);B=(246,DEPTH)
notch=[(TL[0]+OX-20,0),(TL[0]+OX,TL[1]+OY),(B[0]+OX,B[1]+OY),(TR[0]+OX,TR[1]+OY),(TR[0]+OX+20,0)]
# ---- collar: cut the V, outline its edges
cimg=Image.open(PL['g_воротник']['img']).convert('RGBA');C=np.array(cimg)
mask=Image.new('L',cimg.size,0);ImageDraw.Draw(mask).polygon(notch,fill=255);m=np.array(mask)>0
C[m,3]=0
out=Image.fromarray(C);d=ImageDraw.Draw(out)
OUTL=(40,16,22,255);LW=8
for a,b in ((notch[1],notch[2]),(notch[2],notch[3])): d.line([a,b],fill=OUTL,width=LW)
for p_ in (notch[2],): d.ellipse([p_[0]-LW/2,p_[1]-LW/2,p_[0]+LW/2,p_[1]+LW/2],fill=OUTL)
out.save('/home/claude/vcollar/p4_воротник_V.png')
# ---- head: extend the neck down so it always fills the V
himg=Image.open(PL['g_голова']['img']).convert('RGBA');Hm=np.array(himg)
NP=np.array(notch[1:4],float)
# dense notch interior samples (crop region below the collar top)
from matplotlib.path import Path as MP
xs,ys=np.meshgrid(np.arange(min(NP[:,0]),max(NP[:,0]),4),np.arange(min(NP[:,1]),max(NP[:,1]),4));S=np.c_[xs.ravel(),ys.ravel()]
S=S[MP(NP).contains_points(S)]
need=np.vstack([collar_to_head_px(S,i) for i in range(N)])
hull=MultiPoint([tuple(p) for p in need]).convex_hull.buffer(20)
# stub colour and outline colour from the head image around the stub
stub_c=tuple(int(v) for v in np.median(Hm[1165:1195,800:900,:3].reshape(-1,3),axis=0))+(255,)
print('stub colour',stub_c,'need hull bounds',np.round(hull.bounds))
neck=Image.new('RGBA',himg.size,(0,0,0,0));dn=ImageDraw.Draw(neck)
poly=[tuple(p) for p in np.array(hull.exterior.coords)]
dn.polygon(poly,fill=stub_c)
# side outlines: draw the whole hull outline, the top part ends up under the chin (head art drawn over it)
dn.line(poly+[poly[0]],fill=OUTL,width=10)
neck.alpha_composite(himg)       # original head on top of the neck
neck.save('/home/claude/vcollar/p4_голова_neck.png')
json.dump({'notch':notch},open('/home/claude/vcollar/vparams.json','w'))
