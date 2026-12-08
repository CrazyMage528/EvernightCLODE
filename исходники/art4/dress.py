import sys;sys.path.insert(0,'/home/claude/art4');from common import *
im=load('/home/claude/gpt/p3_v2_платье.png');H,W=im.shape[:2];L=lab(im)
DY,DX=230,160
coat=np.median(L[1000:1100,900:1000].reshape(-1,3),axis=0)
for (x0,y0,x1,y1) in [(370,820,540,1120),(700,840,760,1190)]:
    sub=L[y0:y1,x0:x1];m=cv2.dilate((sub[:,:,1]>145).astype(np.uint8),np.ones((3,3),np.uint8))>0;sub[m]=coat;L[y0:y1,x0:x1]=sub
out=unlab(L,im)
x0,y0,x1,y1=790,280,1000,620;red=np.zeros((H,W),np.uint8);red[y0:y1,x0:x1]=(lab(im)[y0:y1,x0:x1,1]>150)
cnt,_=cv2.findContours(red,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);hull=cv2.convexHull(max(cnt,key=cv2.contourArea));hm=np.zeros((H,W),np.uint8);cv2.fillPoly(hm,[hull],255)
hm=cv2.dilate(hm,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(31,31)))
patchmask=cv2.GaussianBlur(hm,(5,5),1.5).astype(np.float32)/255
M=np.float32([[1,0,DX],[0,1,DY]]);patch=cv2.warpAffine(im,M,(W,H));mm=cv2.warpAffine(patchmask,M,(W,H))
# erase original: region R = hull dilated + spike box
R=hm.copy();cv2.rectangle(R,(838,270),(900,412),255,-1)
Rf=cv2.GaussianBlur(R,(5,5),1.2).astype(np.float32)/255
lap=np.median(im[290:310,750:770,:3].reshape(-1,3),axis=0).astype(np.float32);cc=np.median(im[550:570,990:1010,:3].reshape(-1,3),axis=0).astype(np.float32)
A=np.array([801.5,320.]);B=np.array([904.,560.]);d=(B-A)/np.linalg.norm(B-A);n=np.array([-d[1],d[0]])
yy,xx=np.mgrid[0:H,0:W].astype(np.float32);side=(xx-A[0])*n[0]+(yy-A[1])*n[1]
fillc=np.where((side>0)[:,:,None],lap,cc)   # n points left? check sign below
if (np.array([760,330])-A)@n<0: fillc=np.where((side<0)[:,:,None],lap,cc)
o=out.astype(np.float32);o[:,:,:3]=o[:,:,:3]*(1-Rf[:,:,None])+fillc*Rf[:,:,None]
# redraw strap line through, and extend ring arc to the line
E=np.array([935.,450.]);u=np.array([-115.,65.]);u/=np.linalg.norm(u)
# intersection of E+s*u with A+t*d
Mx=np.array([u,-d]).T;s_,t_=np.linalg.solve(Mx,A-E);X=E+s_*u
def lines(c,ss,w):
    cv2.line(c,tuple(((A-d*12)*ss).astype(int)),tuple(((B+d*12)*ss).astype(int)),255,int(w*ss),cv2.LINE_AA)
    cv2.line(c,tuple(((E-u*12)*ss).astype(int)),tuple((X*ss).astype(int)),255,int(w*ss),cv2.LINE_AA)
dkm=aa_draw(im.shape,lambda c,ss:lines(c,ss,13))*Rf;wm=aa_draw(im.shape,lambda c,ss:lines(c,ss,9))*Rf
o[:,:,:3]=o[:,:,:3]*(1-dkm[:,:,None])+np.array([30,24,28],np.float32)*dkm[:,:,None]
o[:,:,:3]=o[:,:,:3]*(1-wm[:,:,None])+np.array([238,234,240],np.float32)*wm[:,:,None]
o[:,:,:3]=o[:,:,:3]*(1-mm[:,:,None])+patch[:,:,:3]*mm[:,:,None];out=np.clip(o,0,255).astype(np.uint8)
cv2.imwrite('/home/claude/art4/p4_платье.png',out)
bg=np.full((H,W,3),(200,230,200),np.float32);a=out[:,:,3:]/255.;c=(out[:,:,:3]*a+bg*(1-a)).astype(np.uint8);cv2.imwrite('chk_dress.jpg',cv2.resize(c,None,fx=0.5,fy=0.5));cv2.imwrite('chk_dress_z.jpg',c[150:900,650:1150])
