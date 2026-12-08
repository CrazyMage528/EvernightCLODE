import cv2,numpy as np,json,sys
from PIL import Image,ImageDraw,ImageFont
sys.path.insert(0,'/home/claude/p');import shoulder as S
AR=json.load(open('/tmp/arms_place.json'));SH=json.load(open('/tmp/sh_place.json'))
FONT=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',15) if __import__('os').path.exists('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf') else None
def lab(img,t):
    bar=Image.new('RGB',(img.shape[1],26),(30,30,30));ImageDraw.Draw(bar).text((6,4),t,fill=(255,255,255),font=FONT)
    return np.vstack([cv2.cvtColor(np.array(bar),cv2.COLOR_RGB2BGR),img])
fitw=lambda p:cv2.resize(p,(1000,int(1000*p.shape[0]/p.shape[1])))
rows=[]
for n,t in (('armL','левая (от зрителя) рука'),('armR','правая рука')):
    a=cv2.imread('%s_fit.jpg'%n);w=a.shape[1]//3
    rows.append(lab(fitw(np.hstack([a[:,:w],a[:,2*w:]])),t+': контур детали с листа на видео | линии: зелёные=видео, красные=деталь, белые=совпали'))
rows.append(lab(fitw(cv2.imread('scr_check2.jpg')),'плечи на кадре без головы: зелёный=линза (1), жёлтый=накладка (2), фиолетовый=руки'))
spr={k:cv2.imread('/home/claude/g/g_%s.png'%k,-1).astype(np.float32) for k in ('рука_Л','рука_П','линза','накладка')}
cols={'рука_Л':(255,0,255),'рука_П':(255,0,255),'линза':(0,200,0),'накладка':(0,200,255)}
fr=[]
for i in (0,9,18,27,36,45):
    g=cv2.imread('/home/claude/v2/st/%02d.png'%(i+1))
    for k,(d,p) in (('рука_Л',('fistL',AR['рука_Л']['p'])),('рука_П',('fistR',AR['рука_П']['p'])),('линза',(SH['линза']['driver'],SH['линза']['p'])),('накладка',(SH['накладка']['driver'],SH['накладка']['p']))):
        a=S.warp(spr[k],d,p,i,g.shape)[...,3]>128;e=cv2.morphologyEx(a.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((2,2),np.uint8))>0;g[e]=cols[k]
    c=g[240:400,510:830].copy();cv2.putText(c,'%d'%i,(4,16),0,0.5,(0,0,255),1);fr.append(c)
rows.append(lab(fitw(np.vstack([np.hstack(fr[:3]),np.hstack(fr[3:])])),'весь цикл (CAD-видео автора): контуры рук и плеч, привязанных к своим звеньям'))
cv2.imwrite(sys.argv[1],np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,88])
