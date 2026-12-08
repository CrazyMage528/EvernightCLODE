import json,sys,numpy as np,cv2
from PIL import Image
exec(open('export_layers.py').read().split("# canvas bounds")[0].replace("print('reference frame',i0)",""))
meta=json.load(open('out/_привязка_слоёв_не_удалять.json'));R=meta['px_per_mm'];xmin=meta['xmin'];ymax=meta['ymax'];CW,CH=meta['canvas']
def src2world(k,i):
    f=AF[k];t=tpl_img(f['src']);src=P4.get(k,{}).get('img');S=Image.open(src) if src else t;fsc=t.size[0]/S.size[0]
    if abs(t.size[1]/S.size[1]-fsc)>0.003: S=t;fsc=1.0
    drv=f['parent'][2:];o=DRV[drv][i,:2];a0=np.radians(DRV[drv][i,2]);c=o+rotm(a0)@np.array([f['x'],f['y']]);a=np.radians(f['a'])+a0;fx=-1 if f['flip'] else 1
    A=rotm(a)@np.diag([fx*f['sx']*fsc,-f['sy']*fsc]);b=c-A@np.array([S.size[0]/2,S.size[1]/2]);return S,A,b
def h3(A,b): M=np.eye(3);M[:2,:2]=A;M[:2,2]=b;return M
Wc=h3(np.array([[R,0],[0,-R]]),np.array([-xmin*R,ymax*R]))
Sh,_,_=src2world('g_голова',0);ah=(np.array(Sh.convert('RGBA'))[...,3]>110).astype(np.uint8)*255
_,Ac0,bc0=src2world('g_воротник',i0)
guide=np.zeros((CH,CW,4),np.uint8)
cols=[(0,120,255),(0,170,90),(230,120,0),(200,0,160)]
N=len(DRV["torso"])
for n,j in enumerate(range(0,N,6)):
    _,Ah,bh=src2world('g_голова',j);_,Acj,bcj=src2world('g_воротник',j)
    M=Wc@h3(Ac0,bc0)@np.linalg.inv(h3(Acj,bcj))@h3(Ah,bh)
    w=cv2.warpAffine(ah,M[:2],(CW,CH),flags=cv2.INTER_LINEAR)
    cn,_=cv2.findContours((w>127).astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    col=cols[n%len(cols)]+(230,)
    cv2.drawContours(guide,cn,-1,col,3,lineType=cv2.LINE_AA)
# keep the guide only around the collar / neck
_,A0,b0=src2world('g_воротник',i0);ca=(np.array(Image.open(P4['g_воротник']['img']).convert('RGBA'))[...,3]>100)
cw=cv2.warpAffine(ca.astype(np.uint8)*255,(Wc@h3(A0,b0))[:2],(CW,CH));ys,xs=np.where(cw>0)
x0,x1,y0,y1=xs.min()-120,xs.max()+120,ys.min()-260,ys.min()+500
mask=np.zeros((CH,CW),bool);mask[max(0,y0):y1,max(0,x0):x1]=True;guide[~mask]=0
Image.fromarray(guide,'RGBA').save('out/слои_PNG/00_подсказка_ход_шеи_у_воротника.png',optimize=True)
print('guide done',x0,x1,y0,y1)
