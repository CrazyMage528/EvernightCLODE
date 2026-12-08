import cv2,numpy as np,sys
g=cv2.imread('/home/claude/work/full/full_001.png');H=np.load('/tmp/H_ai2gif.npy')
S=cv2.imread('/home/claude/g/g_воротник_gpt_rigid.png',-1).astype(np.float32)
PAD=220;Sp=cv2.copyMakeBorder(S,PAD,PAD,0,0,cv2.BORDER_CONSTANT,0)
Hp=H@np.array([[1,0,0],[0,1,-PAD],[0,0,1]]);Hi=np.linalg.inv(Hp)
L=float(sys.argv[1]) if len(sys.argv)>1 else 1045
chin=[(L,698+ (L-1035)*0.29),(1090,714),(1135,716),(1180,709),(1226,694)]
top=[(x,y+4) for x,y in chin];poly=np.array(top+[(1215,765),(L+12,765)],np.float32)
gw=cv2.warpPerspective(g,Hi,(Sp.shape[1],Sp.shape[0]),flags=cv2.INTER_CUBIC).astype(np.float32)
pa=cv2.perspectiveTransform(poly[None],Hi)[0]
SS=4;big=np.zeros((Sp.shape[0]*SS,Sp.shape[1]*SS),np.uint8);pts=np.round(pa*SS).astype(np.int32);cv2.fillPoly(big,[pts],255,cv2.LINE_AA)
m=cv2.resize(big,(Sp.shape[1],Sp.shape[0]),interpolation=cv2.INTER_AREA).astype(np.float32)
bow=np.dstack([gw,m]);n=len(top)
big=np.zeros_like(big);cv2.polylines(big,[pts[list(range(n-1,-1,-1))]],False,255,9*SS,cv2.LINE_AA)
cv2.polylines(big,[pts[[0,n+1]]],False,255,9*SS,cv2.LINE_AA);cv2.polylines(big,[pts[[n-1,n]]],False,255,9*SS,cv2.LINE_AA)
ol=cv2.resize(big,(Sp.shape[1],Sp.shape[0]),interpolation=cv2.INTER_AREA).astype(np.float32)/255*(m/255)
col=np.array([30,20,90],np.float32);bow[...,:3]=bow[...,:3]*(1-ol[...,None])+col*ol[...,None]
a=Sp[...,3:]/255;out=bow.copy();out[...,:3]=Sp[...,:3]*a+bow[...,:3]*(1-a);out[...,3]=np.maximum(Sp[...,3],bow[...,3])
cv2.imwrite('/home/claude/g/g_воротник_bow.png',out.clip(0,255).astype(np.uint8))
c=(out[...,:3]*(out[...,3:]/255)+np.array([60,40,40])*(1-out[...,3:]/255)).astype(np.uint8);cv2.imwrite('bow_chk.jpg',cv2.resize(c[100:700],None,fx=0.7,fy=0.7))
