import cv2, numpy as np, json, sys
A='/mnt/user-data/uploads/Фигурка-качалка/арт/'
art=cv2.imread(A+'кадр_гиф_t027_фигурка.png',cv2.IMREAD_UNCHANGED)
P=json.load(open('fit.json'))
H,W=art.shape[:2]
def place(n,p,canvas):
    t=cv2.imread(A+'шаблон_'+p.get('src',n)+'.png',cv2.IMREAD_UNCHANGED)
    if p.get('flip'): t=t[:,::-1].copy()
    h,w=t.shape[:2]
    a=np.deg2rad(p['a']); c,s=np.cos(a),np.sin(a)
    # screen: y down; positive a = counter-clockwise visually
    M=np.array([[p['sx']*c, p['sy']*s,0],[-p['sx']*s,p['sy']*c,0]],float)
    M[:,2]=np.array([p['x'],p['y']])-M[:,:2]@np.array([w/2,h/2])
    tw=cv2.warpAffine(t,M,(W,H),flags=cv2.INTER_LINEAR,borderValue=(0,0,0,0))
    al=tw[:,:,3:4]/255.
    canvas[:]=canvas*(1-al)+tw[:,:,:3]*al
    return tw[:,:,3]
bg=np.full((H,W,3),(200,230,200),float)
fa=art[:,:,3:4]/255.; ref=bg*(1-fa)+art[:,:,:3]*fa
comp=bg.copy(); edges=np.zeros((H,W),np.uint8)
for n,p in sorted(P.items(),key=lambda kv:kv[1]['z']):
    m=place(n,p,comp)
    e=cv2.morphologyEx((m>128).astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3)))
    edges|=e
ov=ref.copy(); ov[edges>0]=(255,120,0)
out=np.hstack([ov,comp])
s=float(sys.argv[1]) if len(sys.argv)>1 else 0.55
cv2.imwrite('ov.png',cv2.resize(out.astype(np.uint8),None,fx=s,fy=s,interpolation=cv2.INTER_AREA))
pts=[(0,70),(0,106),(-15.5,66),(15.5,66),(-46.11,82.97),(46.11,82.97),(-35.29,95.42),(35.29,95.42),(-30,85),(30,85),(0,14),(-8.5,14),(8.5,14),(-8.5,-16),(8.5,-16)]
img=cv2.imread('ov.png'); s=float(sys.argv[1]) if len(sys.argv)>1 else 0.55
segs=[(0,2),(0,3),(2,4),(3,5),(4,6),(5,7),(10,0),(11,13),(12,14),(11,12),(0,1)]
px=lambda p:(int((529+p[0]/0.1225)*s),int((562-(p[1]-70)/0.1225)*s))
for off in (0,int(W*s)):
  for a,b in segs:
    A=px(pts[a]);B=px(pts[b]); cv2.line(img,(A[0]+off,A[1]),(B[0]+off,B[1]),(0,0,230),2)
  for p in pts:
    q=px(p); cv2.circle(img,(q[0]+off,q[1]),4,(0,0,230),-1)
cv2.imwrite('ov.png',img)
