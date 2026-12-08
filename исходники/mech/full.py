import sys,json;sys.path.insert(0,'/home/claude/mech');from bodies import *
from joints import pin
def rot(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
ARCH=1;BRL_MEM='armL';VIOL=[0.0];TR=[];YLOW=[];TMIN=0.45;GEO=[np.zeros(0)]
def ci(A,ra,B,rb,ref):
    d=np.linalg.norm(B-A)
    if d<1e-9: return None
    if d>ra+rb: VIOL[0]+=d-(ra+rb)
    if d<abs(ra-rb): VIOL[0]+=abs(ra-rb)-d
    a=(ra**2-rb**2+d**2)/(2*d);a=np.clip(a,-ra,ra);h=np.sqrt(max(ra*ra-a*a,0));e=(B-A)/d;n=np.array([-e[1],e[0]])
    c1=A+a*e+h*n;c2=A+a*e-h*n;X=c1 if np.linalg.norm(c1-ref)<np.linalg.norm(c2-ref) else c2
    u=X-A;v=X-B;TR.append(abs(u[0]*v[1]-u[1]*v[0])/max(ra*rb,1e-9));YLOW.append(min(X[1],B[1]));return X
# fixed pins (body frames)
PIN={}
PIN['head_t']=np.array([-12.9,24.5]);PIN['head_h']=pin('torso','head')[1]
PIN['armL_t']=np.array([-2.4,17.3]);PIN['armR_t']=np.array([-9.3,15.6])
PIN['elL_a']=np.array([40.8,0]);PIN['elL_f']=pin('armL','fistL')[1];PIN['elR_a']=np.array([46.1,0]);PIN['elR_f']=pin('armR','fistR')[1]
PIN['brL_h'],PIN['brL_b']=pin('head','braidL')[:2];PIN['brR_h'],PIN['brR_b']=pin('head','braidRm')[:2]
PIN['legL_w']=np.array([-12,-34.5]);PIN['legR_w']=np.array([12,-34.5])
D['braidR']=D['braidRm']
O1=np.array([0.,-20.])
# parameter vector layout
P0=dict(
 aX=11.41,fX=np.radians(-157),xP0=-2.1,aY=4.05,fY=np.radians(-158),yP0=7.5,Pbx=-7.2,Pby=-17.7,Abx=-2.0,Aby=-53.8,Cx=-2.2,Cy=-44.4,
 lQx=5.9,lQy=3.7,lGx=16.9,lGy=-60.,lL=50.,                 # leg link to HS
 hQx=-7.8,hQy=-85.6,a2=10.7,f2=np.radians(306),c2=17.3,y2=5.4,hL=9.7,  # head link to HS2
 rQx=-21.0,rQy=-46.6,re=5.3,rf=np.radians(235),rL=21.9,    # armR ecc rod from O1
 aQx=-39.7,aQy=11.1,aGx=40.1,aGy=0.4,aL=31.3,              # armL link to HS
 fLqx=-14.6,fLqy=-10.7,fLhx=-13.3,fLhy=-27.6,fLL=36.2,     # fistL link to head
 fRqx=7.1,fRqy=-11.2,fRhx=-5.3,fRhy=-26.7,fRL=44.9,        # fistR link to head
 bLqx=32.3,bLqy=26.9,bLgx=7.9,bLgy=14.6,bLL=33.3,          # braidL link to armL
 bRqx=-2.9,bRqy=20.3,bRgx=27.1,bRgy=31.4,bRL=11.1)         # braidR link to torso
KEYS=list(P0)
def body_pose(piv_w,piv_b,th): return piv_w-rot(th)@piv_b
def simulate(q,ref=None):
    VIOL[0]=0.0;TR.clear();YLOW.clear();p=dict(zip(KEYS,q))
    hs=np.hypot(p['hQx']-PIN['head_h'][0],p['hQy']-PIN['head_h'][1]);g=[3*max(0,hs-50)]
    for k in ('lL','hL','rL','aL','fLL','fRL','bLL','bRL','Lrock'): g.append(3*max(0,8-p[k]))
    if ARCH==2: g.append(3*max(0,2-p['te']));g.append(3*max(0,p['te']-14))
    GEO[0]=np.array(g);out={k:np.zeros((N,3)) for k in ('torso','head','armL','armR','fistL','fistR','braidL','braidR','legL','legR')}
    X=p['aX']*np.cos(t+p['fX']);Y=p['aY']*np.cos(2*t+p['fY']);Pb=np.array([p['Pbx'],p['Pby']]);Ab=np.array([p['Abx'],p['Aby']]);C=np.array([p['Cx'],p['Cy']])
    Lrock=np.linalg.norm(world('torso',Ab)[0]-C) if ref is None else ref
    for i in range(N):
        T=D  # targets for branch refs
        Pw=np.array([p['xP0']+X[i],p['yP0']+Y[i]]);Aref=world('torso',Ab)[i]
        if ARCH==2: C=O1+p['te']*np.array([np.cos(t[i]+p['tf']),np.sin(t[i]+p['tf'])])
        Aw=ci(Pw,np.linalg.norm(Ab-Pb),C,p['Lrock'] if 'Lrock' in p else Lrock,Aref)
        if Aw is None: return None
        th=np.arctan2(*(Aw-Pw)[::-1])-np.arctan2(*(Ab-Pb)[::-1]);To=body_pose(Pw,Pb,th);out['torso'][i]=[*To,np.degrees(th)]
        Rt=rot(th)
        # legs (symmetric about x=0)
        for s,sg in (('legL',1),('legR',-1)):
            F=PIN[s+'_w'];Qb=np.array([sg*p['lQx'],p['lQy']]);G=np.array([sg*p['lGx']+X[i],p['lGy']])
            Qref=world(s,Qb)[i];Qw=ci(F,np.linalg.norm(Qb),G,p['lL'],Qref)
            if Qw is None: return None
            a=np.arctan2(*(Qw-F)[::-1])-np.arctan2(*Qb[::-1]);out[s][i]=[*body_pose(F,np.zeros(2),a),np.degrees(a)]
        # head
        Hw=To+Rt@PIN['head_t'];Qb=np.array([p['hQx'],p['hQy']])-PIN['head_h'];G=np.array([p['a2']*np.cos(t[i]+p['f2'])+p['c2'],p['y2']])
        Qw=ci(Hw,np.linalg.norm(Qb),G,p['hL'],world('head',np.array([p['hQx'],p['hQy']]))[i])
        if Qw is None: return None
        a=np.arctan2(*(Qw-Hw)[::-1])-np.arctan2(*Qb[::-1]);Ho=body_pose(Hw,PIN['head_h'],a);out['head'][i]=[*Ho,np.degrees(a)];Rh=rot(a)
        # armR: ecc rod
        Sw=To+Rt@PIN['armR_t'];Qb=np.array([p['rQx'],p['rQy']]);G=O1+p['re']*np.array([np.cos(t[i]+p['rf']),np.sin(t[i]+p['rf'])])
        Qw=ci(Sw,np.linalg.norm(Qb),G,p['rL'],world('armR',Qb)[i])
        if Qw is None: return None
        a=np.arctan2(*(Qw-Sw)[::-1])-np.arctan2(*Qb[::-1]);out['armR'][i]=[*Sw,np.degrees(a)]
        # armL: link to HS
        Sw=To+Rt@PIN['armL_t'];Qb=np.array([p['aQx'],p['aQy']]);G=np.array([p['aGx']+X[i],p['aGy']])
        Qw=ci(Sw,np.linalg.norm(Qb),G,p['aL'],world('armL',Qb)[i])
        if Qw is None: return None
        a=np.arctan2(*(Qw-Sw)[::-1])-np.arctan2(*Qb[::-1]);out['armL'][i]=[*Sw,np.degrees(a)]
        # fists: pinned at elbow, link to head
        for f,arm,el_a,el_f,qk,hk,lk in (('fistL','armL','elL_a','elL_f','fLq','fLh','fLL'),('fistR','armR','elR_a','elR_f','fRq','fRh','fRL')):
            ao=out[arm][i];E=ao[:2]+rot(np.radians(ao[2]))@PIN[el_a];Qf=np.array([p[qk+'x'],p[qk+'y']])-PIN[el_f]
            Gh=Ho+Rh@np.array([p[hk+'x'],p[hk+'y']]);Qw=ci(E,np.linalg.norm(Qf),Gh,p[lk],world(f,np.array([p[qk+'x'],p[qk+'y']]))[i])
            if Qw is None: return None
            a=np.arctan2(*(Qw-E)[::-1])-np.arctan2(*Qf[::-1]);out[f][i]=[*body_pose(E,PIN[el_f],a),np.degrees(a)]
        # braids
        for b,hp,bp,qk,mem,gk,lk in (('braidL','brL_h','brL_b','bLq',BRL_MEM,'bLg','bLL'),('braidR','brR_h','brR_b','bRq','torso','bRg','bRL')):
            Bw=Ho+Rh@PIN[hp];Qb=np.array([p[qk+'x'],p[qk+'y']])-PIN[bp];mo=out[mem][i];G=mo[:2]+rot(np.radians(mo[2]))@np.array([p[gk+'x'],p[gk+'y']])
            Qw=ci(Bw,np.linalg.norm(Qb),G,p[lk],world(b,np.array([p[qk+'x'],p[qk+'y']]))[i])
            if Qw is None: return None
            a=np.arctan2(*(Qw-Bw)[::-1])-np.arctan2(*Qb[::-1]);out[b][i]=[*body_pose(Bw,PIN[bp],a),np.degrees(a)]
    return out
# evaluation points per body (body frames) — representative visible points
EV={'torso':[[-12.9,24.5],[-12,-30],[12,-30],[0,0]],'head':[[0,0],[-6.9,-39.5],[20,10],[-25,10]],'fistL':[[0,0],[-3.8,-22.9]],'fistR':[[0,0],[12.2,-22.9]],
    'braidL':[[0,0],[26.8,44.8]],'braidR':[[0,0],[-28,44.8]],'legL':[[0,15],[0,40]],'legR':[[0,15],[0,40]]}
W={'torso':1,'head':1.5,'fistL':1,'fistR':1,'braidL':0.6,'braidR':0.6,'legL':0.6,'legR':0.6}
def errors(out):
    r=[];rep={}
    for b,pts in EV.items():
        e=[]
        for pt in pts:
            sim=np.array([out[b][i,:2]+rot(np.radians(out[b][i,2]))@np.array(pt) for i in range(N)]);tg=world(b,np.array(pt,float));e.append(sim-tg)
        e=np.array(e);r.append(W[b]*e.ravel());rep[b]=(np.sqrt((e**2).sum(-1).mean()),np.linalg.norm(e,axis=-1).max())
    r.append([10*VIOL[0]]);rep['viol']=(VIOL[0],0)
    tr=np.array(TR);yl=np.array(YLOW);pen=np.r_[60*np.maximum(0,TMIN-tr),6*np.maximum(0,-44-yl)];r.append(pen);r.append(GEO[0]);rep['tmin']=(tr.min() if len(tr) else 0,yl.min() if len(yl) else 0)
    return np.concatenate(r),rep
if __name__=='__main__':
    # load individual fits where available
    q=np.array([P0[k] for k in KEYS],float)
    out=simulate(q)
    if out is None: print('initial sim failed')
    else:
        r,rep=errors(out);print('initial: '+'  '.join('%s %.1f/%.1f'%(k,*v) for k,v in rep.items()))
