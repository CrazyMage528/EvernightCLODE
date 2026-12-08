import json,numpy as np,cv2,sys
sys.path.insert(0,'/home/claude/p');import shoulder as S
pivot=np.array([float(sys.argv[1]),float(sys.argv[2])]);depth=float(sys.argv[3]);logs=float(sys.argv[4])
F=json.load(open('/home/claude/v2/final_gpt.json'));P=F['parts']
P['g_воротник']['img']='/home/claude/g/g_воротник_v6.png'
col=cv2.imread(P['g_воротник']['img'],-1);ch,cw=col.shape[:2];pc=P['g_воротник']['p']
hd=cv2.imread('/home/claude/gpt/p3_v2_голова.png',-1);hh,hw=hd.shape[:2]
NB=np.array([846.,1190.]);ph=P['g_голова']['p'];sh=np.exp(logs)*0.5
D=json.load(open('/home/claude/v2/drivers.json'));headN=[]
for i in range(54):
    X,Y,a=S.D['armR'][i];cc=np.array([X,Y])+S.Rimg(a)@np.array(pc[:2]);Rc=np.exp(pc[3])*S.Rimg(pc[2]+a)
    Vst=cc+Rc@(pivot-[cw/2,ch/2]);headN.append([float(Vst[0]),float(Vst[1]),float(S.D['head'][i][2])])
a=headN[0][2];Rh=sh*S.Rimg(ph[2]+a);c=np.array(headN[0][:2])+Rh@(np.array([hw/2,hh/2])-NB)+S.Rimg(ph[2]+a)@np.array([0,depth])
dd=S.Rimg(a).T@(c-np.array(headN[0][:2]))
P['g_голова'].update(img='/home/claude/gpt/p3_v2_голова.png',driver='headN',p=[float(dd[0]),float(dd[1]),ph[2],logs,logs])
D['headN']=headN;json.dump(D,open('/home/claude/v2/drivers.json','w'))
json.dump(F,open('/home/claude/v2/final_gpt.json','w'),ensure_ascii=False,indent=0)
c_=json.load(open('/home/claude/work/cad.json'));K=0.347;X0=655;yP=c_['geo']['yP']
c_['drv']['headN']=[[(x-X0)*K,(yP-y)*K-10,a] for x,y,a in headN];json.dump(c_,open('/home/claude/work/cad.json','w'))
print('head p',np.round(P['g_голова']['p'],3))
