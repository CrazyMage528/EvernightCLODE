import cv2,numpy as np
src='/home/claude/g/g_воротник_v3_up.png';dst='/home/claude/g/g_воротник_v4.png'
s=cv2.imread(src,-1).astype(np.float32);h,w=s.shape[:2]
L=cv2.cvtColor(s[...,:3].astype(np.uint8),cv2.COLOR_BGR2LAB).astype(np.float32)
cx,cy=218.,405.;R=170.
Y,X=np.mgrid[0:h,0:w].astype(np.float32);r=np.hypot(X-cx,Y-cy)
red=(L[...,1]>150)&(s[...,3]>100)
flower=(r<R+12)&(red|((L[...,0]<70)&(r<R+12)&(r>60)))   # petals + their black outline ring
flower=cv2.dilate(flower.astype(np.uint8),np.ones((5,5),np.uint8))&(r<R+16).astype(np.uint8)
redc=np.median(s[...,:3][red&(r>110)&(r<150)],0);pink=np.median(s[...,:3][red&(r>60)&(r<100)&(L[...,0]>L[...,0][red].mean())],0)
dark=np.median(s[...,:3][(L[...,0]<50)&(s[...,3]>200)&(r<R+12)&(r>R-30)],0);print('red',redc,'pink',pink,'dark',dark)
# 1) remove the 8-petal flower: inpaint colour and alpha from surroundings
base=s.copy();m8=flower.astype(np.uint8)
for ch in range(4):
    base[...,ch]=cv2.inpaint(s[...,ch].clip(0,255).astype(np.uint8),m8,9,cv2.INPAINT_TELEA)
# 2) four round lobes along the cross arms (supersampled for clean edges)
SS=4;d=0.55*R;rho=0.5*R;ow=13
def disk_mask(rad):
    big=np.zeros((h*SS,w*SS),np.uint8)
    for dx,dy in ((d,0),(-d,0),(0,d),(0,-d)):
        cv2.circle(big,(int((cx+dx)*SS),int((cy+dy)*SS)),int(rad*SS),255,-1,cv2.LINE_AA)
    cv2.circle(big,(int(cx*SS),int(cy*SS)),int(d*SS),255,-1,cv2.LINE_AA)
    return cv2.resize(big,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255
outer=disk_mask(rho+ow);fill=disk_mask(rho)
inner=np.zeros((h*SS,w*SS),np.uint8)
for dx,dy in ((d,0),(-d,0),(0,d),(0,-d)):
    cv2.circle(inner,(int((cx+dx*1.1)*SS),int((cy+dy*1.1)*SS)),int(rho*0.55*SS),255,-1,cv2.LINE_AA)
inner=cv2.GaussianBlur(cv2.resize(inner,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32)/255,(0,0),6)
out=base.copy()
a=outer[...,None];out[...,:3]=out[...,:3]*(1-a)+dark*a;out[...,3]=np.maximum(out[...,3],outer*255)
a=fill[...,None];col=redc*(1-0.45*inner[...,None])+pink*(0.45*inner[...,None]);out[...,:3]=out[...,:3]*(1-a)+col*a
# 3) keep the original centre emblem (white ring + cross), without the black notch tips of the old petals
em=(r<88).astype(np.float32);em[(L[...,0]<70)&(r>62)]=0;em=cv2.GaussianBlur(em,(0,0),1.2)[...,None]
out[...,:3]=out[...,:3]*(1-em)+s[...,:3]*em
cv2.imwrite(dst,out.clip(0,255).astype(np.uint8))
c=(out[...,:3]*(out[...,3:]/255)+np.array([60,40,40])*(1-out[...,3:]/255)).astype(np.uint8);cv2.imwrite('flower4.jpg',cv2.resize(c[150:650,0:500],None,fx=1.0,fy=1.0))
