import cv2,numpy as np,sys
sys.path.insert(0,'/home/claude/p');import fit as Fm
import json
name,tpath=sys.argv[1],sys.argv[2];init=json.loads(sys.argv[3]) if len(sys.argv)>3 else None
if init and 'angles' in init: init['angles']=range(*init['angles'])
if init and 'scales' in init: init['scales']=np.geomspace(*init['scales'])
T=cv2.imread(tpath)
PAD=int(init.pop('pad',0)) if init else 0
ITERS=init.pop('iters',None) if init else None
if PAD:
    T=cv2.copyMakeBorder(T,PAD,PAD,PAD,PAD,cv2.BORDER_REPLICATE);T=cv2.GaussianBlur(T,(0,0),0.01)
    if 'Hfile' in init: Hh=np.load(init['Hfile']);Hh=np.array([[1,0,PAD],[0,1,PAD],[0,0,1]])@Hh;np.save('/tmp/_H_%s.npy'%name,Hh);init['Hfile']='/tmp/_H_%s.npy'%name
for iters in ((0,3) if ITERS is None else (ITERS,)):
    ws,maps,Hm=Fm.fit(name,T,iters=iters,init=init)
    print(name,'iters',iters,'line err',np.round(Fm.report(ws,T),2),Fm.report2(ws,T))
cv2.imwrite('w_%s.png'%name,ws.clip(0,255).astype(np.uint8))
a=ws[...,3:4]/255;ov=(T*(1-0.5*a)+ws[...,:3]*0.5*a).astype(np.uint8)
Lt=Fm.lines(T)>0.35;Ls=Fm.lines(ws)>0.35;inner=cv2.dilate((ws[...,3]>128).astype(np.uint8),np.ones((15,15),np.uint8))>0
diff=np.full(T.shape,40,np.uint8);diff[Lt&inner]=(0,200,0);diff[Ls]=(0,0,255);diff[Lt&Ls]=(255,255,255)
# edge check: sprite contour over target
c=T.copy();cs,_=cv2.findContours((ws[...,3]>128).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);cv2.drawContours(c,cs,-1,(255,0,255),1)
cv2.imwrite('%s_fit.jpg'%name,np.hstack([c,ov,diff]))
