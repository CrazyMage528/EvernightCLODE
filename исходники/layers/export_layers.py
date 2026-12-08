# Export every visible art layer onto one common canvas, at the author's reference pose, aligned (same canvas size for all layers)
import json,base64,io,sys,os
import numpy as np,cv2
from PIL import Image
W='/home/claude/work'
AF=json.load(open(W+'/afit.json'));TPL=json.load(open(W+'/tpl_author.json'));ORDER=json.load(open(W+'/aorder.json'))
CAD=json.load(open(W+'/cad.json'));P4=json.load(open('/home/claude/v2/final_gpt4.json'))['parts']
DRV={k:np.array(v,float) for k,v in CAD['drv'].items()}
# reference frame: torso and head closest to their mean tilt
tor=DRV['torso'][:,2];hd=DRV['headN'][:,2];i0=int(np.argmin(np.abs(tor-tor.mean())+np.abs(hd-hd.mean())));print('reference frame',i0)
R=25.0   # px per mm on the canvas
def rotm(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
def tpl_img(src): return Image.open(io.BytesIO(base64.b64decode(TPL[src].split(',')[1]))).convert('RGBA')
LAY=[]
for k in ORDER:
    f=AF[k]
    if not f.get('vis',True): continue
    t=tpl_img(f['src']);src=P4.get(k,{}).get('img')
    S=Image.open(src).convert('RGBA') if src else t
    fsc=t.size[0]/S.size[0]
    if abs(t.size[1]/S.size[1]-fsc)>0.003: S=t;fsc=1.0
    drv=f['parent'][2:];o=DRV[drv][i0,:2];a0=np.radians(DRV[drv][i0,2])
    c=o+rotm(a0)@np.array([f['x'],f['y']]);a=np.radians(f['a'])+a0;fx=-1 if f['flip'] else 1
    # source px (u,v) -> world mm: c + rot(a) @ (fx*sx*fsc*(u-W/2), -sy*fsc*(v-H/2))
    Ws,Hs=S.size;A=rotm(a)@np.diag([fx*f['sx']*fsc,-f['sy']*fsc]);b=c-A@np.array([Ws/2,Hs/2])
    LAY.append(dict(id=k,drv=drv,S=S,A=A,b=b,o=o,a0=a0))
# canvas bounds
pts=[]
for L in LAY:
    Ws,Hs=L['S'].size;al=np.array(L['S'])[...,3]>10;ys,xs=np.where(al)
    C=np.array([[xs.min(),ys.min()],[xs.max(),ys.min()],[xs.max(),ys.max()],[xs.min(),ys.max()]],float);pts.append(C@L['A'].T+L['b'])
pts=np.vstack(pts);xmin,ymin=pts.min(0)-6;xmax,ymax=pts.max(0)+6
CW,CH=int(np.ceil((xmax-xmin)*R)),int(np.ceil((ymax-ymin)*R));print('canvas %dx%d px, %.1fx%.1f mm'%(CW,CH,xmax-xmin,ymax-ymin))
# world -> canvas: X=(x-xmin)*R, Y=(ymax-y)*R
Wc=np.array([[R,0],[0,-R]]);bc=np.array([-xmin*R,ymax*R])
meta=dict(frame=int(i0),px_per_mm=R,xmin=float(xmin),ymax=float(ymax),canvas=[CW,CH],layers=[])
os.makedirs('/home/claude/layers/out/слои_PNG',exist_ok=True)
comp=np.zeros((CH,CW,4),np.float32);imgs=[]
for n,L in enumerate(LAY,1):
    M=Wc@L['A'];t=Wc@L['b']+bc;Mx=np.c_[M,t]
    s=np.array(L['S']).astype(np.float32)/255.0;s[...,:3]*=s[...,3:4]            # premultiply
    w=cv2.warpAffine(s,Mx,(CW,CH),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0));w=np.clip(w,0,1)
    comp=w+comp*(1-w[...,3:4])
    al=w[...,3:4];rgb=np.where(al>1e-4,w[...,:3]/np.maximum(al,1e-4),0)
    out=(np.concatenate([np.clip(rgb,0,1),al],-1)*255+0.5).astype(np.uint8);im=Image.fromarray(out,'RGBA')
    name='%02d_%s'%(n,L['id']);im.save('/home/claude/layers/out/слои_PNG/%s.png'%name,optimize=True);imgs.append((name,im))
    meta['layers'].append(dict(file=name+'.png',id=L['id'],driver=L['drv'],driver_pose_at_frame=[float(L['o'][0]),float(L['o'][1]),float(np.degrees(L['a0']))],src_affine_to_canvas=Mx.tolist()))
    print(name,'done',flush=True)
al=comp[...,3:4];rgb=np.where(al>1e-4,comp[...,:3]/np.maximum(al,1e-4),0)
prev=Image.fromarray((np.concatenate([np.clip(rgb,0,1),al],-1)*255+0.5).astype(np.uint8),'RGBA')
prev.save('/home/claude/layers/out/вся_фигурка_вместе.png',optimize=True)
json.dump(meta,open('/home/claude/layers/out/_привязка_слоёв_не_удалять.json','w'),ensure_ascii=False,indent=1)
# layered PSD
from psd_tools import PSDImage
from psd_tools.api.layers import PixelLayer
psd=PSDImage.new('RGBA',(CW,CH))
for name,im in imgs:
    bb=im.getbbox();crop=im.crop(bb);lay=PixelLayer.frompil(crop,psd,name,top=bb[1],left=bb[0]);psd.append(lay)
psd.save('/home/claude/layers/out/фигурка_слои.psd');print('psd saved')
