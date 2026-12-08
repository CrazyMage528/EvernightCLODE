import cv2,numpy as np,sys
vy=float(sys.argv[1]) if len(sys.argv)>1 else 318
s=cv2.imread('/home/claude/g/g_воротник_v5f.png',-1).astype(np.float32);h,w=s.shape[:2]
L=cv2.cvtColor(s[...,:3].astype(np.uint8),cv2.COLOR_BGR2LAB).astype(np.float32)
wh=(L[...,0]>200)&(np.abs(L[...,1]-128)<10)&(s[...,3]>200)
old=[]
for x in range(350,641,5):
    ys=np.where(wh[250:800,x])[0];old.append((x,ys.min()+250))
tipL=(352,289);Vn=(498,vy);tipR=(640,282)
SS=4
def poly_mask(pts):
    big=np.zeros((h*SS,w*SS),np.uint8);cv2.fillPoly(big,[np.round(np.array(pts)*SS).astype(np.int32)],255,cv2.LINE_AA)
    return cv2.resize(big,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
def line_mask(pts,th):
    big=np.zeros((h*SS,w*SS),np.uint8);cv2.polylines(big,[np.round(np.array(pts)*SS).astype(np.int32)],False,255,int(th*SS),cv2.LINE_AA)
    return cv2.resize(big,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
fill=poly_mask([tipL,Vn,tipR]+[(x,y+2) for x,y in old[::-1]])
white=np.array([241,236,243.]);dark=np.array([16,16,25.])
out=s.copy()
a=fill[...,None];out[...,:3]=out[...,:3]*(1-a)+white*a;out[...,3]=np.maximum(out[...,3],fill*255)
fold=line_mask([(x,y-4) for x,y in old if 365<x<625],5)*fill   # old V edge becomes a thin fold line
a=fold[...,None]*0.85;out[...,:3]=out[...,:3]*(1-a)+dark*a
edge=line_mask([(tipL[0],tipL[1]-5),(Vn[0],Vn[1]-6),(tipR[0],tipR[1]-5)],12)
a=edge[...,None];out[...,:3]=out[...,:3]*(1-a)+dark*a;out[...,3]=np.maximum(out[...,3],edge*255)
cv2.imwrite('/home/claude/g/g_воротник_v6.png',out.clip(0,255).astype(np.uint8))
c=(out[...,:3]*(out[...,3:]/255)+np.array([60,40,40])*(1-out[...,3:]/255)).astype(np.uint8);cv2.imwrite('v6_top.jpg',c[220:560,250:750])
