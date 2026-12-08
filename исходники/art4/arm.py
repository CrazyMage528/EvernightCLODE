import sys;sys.path.insert(0,'/home/claude/art4');from common import *
im=load('/home/claude/gpt/p3_рука_Л.png');H,W=im.shape[:2];L=lab(im)
al=(im[:,:,3]>128).astype(np.uint8)
# fist mask: dark component at top
dk=((L[:,:,0]<95)&(al>0)).astype(np.uint8);dk[420:,:]=0
cnt,_=cv2.findContours(dk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);fist=np.zeros((H,W),np.uint8);cv2.drawContours(fist,[max(cnt,key=cv2.contourArea)],-1,1,-1)
fist=cv2.morphologyEx(fist,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41)));fist=cv2.morphologyEx(fist,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
# erase ring: near-black pixels outside fist (dilated) in y 250..520
fd=cv2.dilate(fist,np.ones((5,5),np.uint8))
ring=((L[:,:,0]<60)&(fd==0)&(al>0)).astype(np.uint8);ring[:250]=0;ring[520:]=0
ring[:,:30]=0;ring[:,W-150:]=0
white=np.median(im[600:700,250:400,:3].reshape(-1,3),axis=0)
base=im.copy();base[:,:,:3]=np.where(cv2.dilate(ring,np.ones((5,5),np.uint8))[:,:,None]>0,white,base[:,:,:3])
# slim silhouette: allowed region polygon
S=np.zeros((H,W),np.uint8)
poly=np.array([(112,340),(472,340),(500,520),(600,760),(640,956),(160,956),(118,700),(98,520)],np.int32)
cv2.fillPoly(S,[poly],1);S=np.maximum(S,cv2.dilate(fist,np.ones((9,9),np.uint8)))
newa=(al&S).astype(np.uint8)
newa=cv2.morphologyEx(newa,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
# outline on new cut edges (where old interior)
er=cv2.erode(newa,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(23,23)))
oldin=cv2.erode(al,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25)))
ol=((newa>0)&(er==0)&(oldin>0)).astype(np.float32);ol=cv2.GaussianBlur(ol,(5,5),1.2)
olc=np.array([24,18,22],np.float32)
out=base.astype(np.float32);out[:,:,:3]=out[:,:,:3]*(1-ol[:,:,None])+olc*ol[:,:,None]
A=cv2.GaussianBlur(newa.astype(np.float32),(5,5),1.0);out[:,:,3]=np.minimum(out[:,:,3],A*255)
# cuff
def cuff_poly(c,ss):
    pts=np.array([(110,318),(474,318),(496,505),(400,516),(300,520),(200,516),(104,505)],np.float32)*ss;cv2.fillPoly(c,[pts.astype(np.int32)],255,cv2.LINE_AA)
cm=aa_draw(im.shape,cuff_poly)
def cuff_line(c,ss):
    pts=np.array([(110,318),(104,505),(200,516),(300,520),(400,516),(496,505),(474,318)],np.float32)*ss;cv2.polylines(c,[pts.astype(np.int32)],True,255,int(12*ss),cv2.LINE_AA)
    for x in np.linspace(150,440,7):
        cv2.line(c,(int(x*ss),int(330*ss)),(int((x+(x-300)*0.04)*ss),int((503+14*(1-((x-300)/200)**2))*ss)),128,int(6*ss),cv2.LINE_AA)
cl=aa_draw(im.shape,cuff_line)
cw=np.array([238,236,242],np.float32)
out[:,:,:3]=out[:,:,:3]*(1-cm[:,:,None])+cw*cm[:,:,None];out[:,:,3]=np.maximum(out[:,:,3],cm*255)
rib=np.clip(cl*2,0,1)*(cl<0.6);edge=np.clip((cl-0.5)*2,0,1)
ribc=np.array([200,190,200],np.float32)
out[:,:,:3]=out[:,:,:3]*(1-rib[:,:,None])+ribc*rib[:,:,None]
out[:,:,:3]=out[:,:,:3]*(1-edge[:,:,None])+olc*edge[:,:,None]
# fist back on top
fm=cv2.GaussianBlur(fist.astype(np.float32),(3,3),0.7)
out[:,:,:3]=out[:,:,:3]*(1-fm[:,:,None])+im[:,:,:3].astype(np.float32)*fm[:,:,None];out[:,:,3]=np.maximum(out[:,:,3],fm*im[:,:,3])
out=np.clip(out,0,255).astype(np.uint8);cv2.imwrite('/home/claude/art4/p4_рука_Л.png',out)
bg=np.full((H,W,3),(200,230,200),np.float32);a=out[:,:,3:]/255.;cv2.imwrite('chk_arm.jpg',cv2.resize((out[:,:,:3]*a+bg*(1-a)).astype(np.uint8),None,fx=0.6,fy=0.6))
