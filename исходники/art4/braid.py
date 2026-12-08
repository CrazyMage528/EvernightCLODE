import sys;sys.path.insert(0,'/home/claude/art4');from common import *
for name in ('коса_Л','коса_П'):
    im=load(f'/home/claude/gpt/p3_{name}.png');H,W=im.shape[:2];L=lab(im);al=im[:,:,3]>10
    out=L.copy();yy=np.mgrid[0:H,0:W][0]/H;tg=np.clip((yy-0.35)/0.6,0,1)   # gradient towards bottom
    ol=al&(L[:,:,0]<75);back=al&~ol&((L[:,:,1]>162)|((L[:,:,0]<205)&(L[:,:,1]>150)));front=al&~ol&~back
    for m,top,bot in ((front,(238,142,125),(220,146,117)),(back,(197,153,124),(181,151,114))):
        med=np.median(L[m],axis=0)
        for c in range(3):
            tgt=np.array(top[c])*(1-tg)+np.array(bot[c])*tg
            k=0.8 if c==0 else 0.5
            out[:,:,c]=np.where(m,tgt+(L[:,:,c]-med[c])*k,out[:,:,c])
    # outline: warm dark red-brown
    out[:,:,0]=np.where(ol,np.clip(L[:,:,0]*1.25+10,0,255),out[:,:,0]);out[:,:,1]=np.where(ol,128+(L[:,:,1]-128)*1.3+6,out[:,:,1]);out[:,:,2]=np.where(ol,128+(L[:,:,2]-128)*1.2+4,out[:,:,2])
    # smooth class seams slightly
    res=unlab(out,im);cv2.imwrite(f'/home/claude/art4/p4_{name}.png',res)
    bgc=np.full((H,W,3),(200,230,200),np.float32);a=res[:,:,3:]/255.;cv2.imwrite(f'chk_{name}.jpg',cv2.resize((res[:,:,:3]*a+bgc*(1-a)).astype(np.uint8),None,fx=0.5,fy=0.5))
