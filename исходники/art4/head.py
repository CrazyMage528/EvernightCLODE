import sys;sys.path.insert(0,'/home/claude/art4');from common import *
im=load('/home/claude/gpt/p3_v2_голова.png');H,W=im.shape[:2]
FLOWER=(940,120,1260,470)
EYES=[dict(p0=(415,775),p1=(667,747),keep=[],box=(395,720,700,920),flick=(405,770,470,850)),
      dict(p0=(840,710),p1=(1100,685),keep=[(972,668,1030,735)],box=(820,660,1120,880),flick=(1058,690,1100,760))]
L0=lab(im);hair=((L0[:,:,1]>139)&(L0[:,:,0]>140)).astype(np.float32)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
for e in EYES:
    (ax,ay),(bx,by)=e['p0'],e['p1'];d=np.array([bx-ax,by-ay],float);ln=np.linalg.norm(d);d/=ln;n=np.array([-d[1],d[0]])
    s_=(xx-ax)*d[0]+(yy-ay)*d[1];t_=(xx-ax)*n[0]+(yy-ay)*n[1]   # along, across (+ = down-ish)
    keep=roi_mask(im.shape,e['keep'])
    L=lab(im)
    dk=(np.abs(t_)<30)&(s_>25)&(s_<ln-25)&(L[:,:,0]<110)&(keep==0)
    tv=t_[dk];sv=s_[dk];tlow=np.percentile(tv,93);ttop=np.percentile(tv,5);print('lid t range',ttop,tlow)
    # sclera
    x0,y0,x1,y1=e['box'];inbox=roi_mask(im.shape,[e['box']])
    scl=((L[:,:,0]>160)&(L[:,:,1]<134)&(t_>tlow-4)&(inbox>0)).astype(np.uint8)
    scl=cv2.morphologyEx(scl,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));scl=cv2.dilate(scl,np.ones((5,5),np.uint8)).astype(np.float32);scl=cv2.GaussianBlur(scl,(5,5),1.2)*cv2.GaussianBlur((L[:,:,0]>110).astype(np.float32),(3,3),0.8)
    skin=np.array(cv2.cvtColor(np.uint8([[[236,135,131]]]),cv2.COLOR_LAB2BGR)[0,0],np.float32)
    im[:,:,:3]=(im[:,:,:3]*(1-scl[:,:,None])+skin*scl[:,:,None]).astype(np.uint8)
    # erase old lid (dark pixels in band) except keep boxes
    band=(np.abs(t_)<26)&(s_>-30)&(s_<ln+32)&(L[:,:,0]<120)&(keep==0)
    fx0,fy0,fx1,fy1=e['flick'];fb=roi_mask(im.shape,[e['flick']])>0
    band=band|(fb&(L[:,:,0]<150))
    m=cv2.dilate(band.astype(np.uint8),np.ones((5,5),np.uint8))
    hz=cv2.dilate(hair.astype(np.uint8),np.ones((9,9),np.uint8))
    ip=cv2.inpaint(im[:,:,:3],m,6,cv2.INPAINT_TELEA);fillskin=(m>0)&(hz==0);im[:,:,:3]=np.where(fillskin[:,:,None],skin.astype(np.uint8),np.where((m>0)[:,:,None],ip,im[:,:,:3]))
    T=28;ext=8;off=tlow+5-T/2;A=np.array([ax,ay])-d*ext+n*off;B=np.array([bx,by])+d*ext+n*off
    def draw(c,ss): cv2.line(c,tuple((A*ss).astype(int)),tuple((B*ss).astype(int)),255,int(T*ss),cv2.LINE_AA)
    bar=aa_draw(im.shape,draw)*(1-cv2.GaussianBlur(hair,(5,5),1.5)*keep);im=over(im,bar,(30,22,28))
# pastel hair everywhere except red irises and flower
L=lab(im);iris=((L[:,:,1]>150)&(L[:,:,0]<185)).astype(np.float32)
x0,y0,x1,y1=FLOWER;fl=np.zeros((H,W),np.uint8);dk=(L[y0:y1,x0:x1,0]<90).astype(np.uint8)
cnt,_=cv2.findContours(dk,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);big=max(cnt,key=cv2.contourArea);sub=np.zeros_like(dk);cv2.drawContours(sub,[big],-1,1,-1);fl[y0:y1,x0:x1]=sub
fl=cv2.dilate(fl,np.ones((3,3),np.uint8)).astype(np.float32)
excl=1-np.maximum(cv2.GaussianBlur(iris,(7,7),2),fl)
im=pastel(im,excl)
Ls=lab(im);a=Ls[:,:,1];w=np.clip((a-134)/8,0,1)*fl
Ls[:,:,1]=128+(a-128)*(1-0.9*w)+2*w;Ls[:,:,2]=128+(Ls[:,:,2]-128)*(1-0.9*w)-3*w
Ls[:,:,0]=np.where(Ls[:,:,0]>200,Ls[:,:,0]*(1-0.05*fl),Ls[:,:,0]*(1-0.1*w))
im=unlab(Ls,im)
cv2.imwrite('/home/claude/art4/p4_голова.png',im)
bg=np.full((H,W,3),(200,230,200),np.float32);a=im[:,:,3:]/255.;c=(im[:,:,:3]*a+bg*(1-a)).astype(np.uint8);cv2.imwrite('/home/claude/art4/chk_head.jpg',c[100:1250,150:1550]);cv2.imwrite('/home/claude/art4/chk_eyes.jpg',c[640:940,380:1140])
