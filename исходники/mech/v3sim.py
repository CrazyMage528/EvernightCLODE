import sys,json;sys.path.insert(0,'/home/claude/mech');from load import *
from joints import pin
def rot(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
D['braidR']=D['braidRm']
VIOL=[0.0];TR=[];YLOW=[];TMIN=0.45
def ci(A,ra,B,rb,ref,tag=''):
    d=np.linalg.norm(B-A)
    if d>ra+rb: VIOL[0]+=d-(ra+rb)
    if d<abs(ra-rb): VIOL[0]+=abs(ra-rb)-d
    a=(ra**2-rb**2+d**2)/(2*d);a=np.clip(a,-ra,ra);h=np.sqrt(max(ra*ra-a*a,0));e=(B-A)/d;n=np.array([-e[1],e[0]])
    c1=A+a*e+h*n;c2=A+a*e-h*n;X=c1 if np.linalg.norm(c1-ref)<np.linalg.norm(c2-ref) else c2
    u=X-A;v=X-B;TR.append(abs(u[0]*v[1]-u[1]*v[0])/max(ra*rb,1e-9));YLOW.append(min(X[1],B[1]));return X
PIN={}
PIN['head_t']=np.array([-12.9,24.5]);PIN['head_h']=pin('torso','head')[1]
PIN['armL_t']=np.array([-2.4,17.3]);PIN['armL_a']=pin('torso','armL')[1] if False else None
PIN['armR_t']=np.array([-9.3,15.6])
from onedof import pin_body
PIN['armL_a']=pin_body('armL','torso',[-2.4,17.3]);PIN['armR_a']=pin_body('armR','torso',[-9.3,15.6])
PIN['elL_a']=np.array([40.8,0]);PIN['elL_f']=pin_body('fistL','armL',[40.8,0]);PIN['elR_a']=np.array([46.1,0]);PIN['elR_f']=pin_body('fistR','armR',[46.1,0])
PIN['brL_h']=np.array([-13.9,-11.5]);PIN['brL_b']=pin_body('braidL','head',[-13.9,-11.5]);PIN['brR_h']=np.array([13.9,-18.1]);PIN['brR_b']=pin_body('braidR','head',[13.9,-18.1])
PIN['legL_w']=np.array([-12,-34.5]);PIN['legR_w']=np.array([12,-34.5]);PIN['legL_b']=pin_body('legL','world',[-12,-34.5]);PIN['legR_b']=pin_body('legR','world',[12,-34.5])
RG=15.0
GL=np.array([-15.,-27.]);GR=np.array([15.,-27.]);GDIR={'GL':1,'GR':-1};GPOS={'GL':GL,'GR':GR}
def crank(g,e,ph,i): O=GPOS[g];return O+e*np.array([np.cos(t[i]+ph),GDIR[g]*np.sin(t[i]+ph)])
SG=-1
VARIANT=[__import__('os').environ.get('VARIANT','E')]
def build_p0():
    p={}
    k=np.load('k3fix_20_35.npy');p.update(Pbx=k[0],Pby=k[1],x0=k[2],A1=k[3],f1=k[4],y0=k[5],A2=k[6],f2=k[7],sd=k[8],sb=k[9],c3=k[10],A3=k[11],f3=k[12],yW=k[13])
    p.update(hQx=-13.4,hQy=-30.8,hGx=-17.4,hGy=26.0,hL=25.5)
    for b,f in (('aL','g2_armL_18_-22_1_-1.npy'),('aR','g2_armR_-18_-22_1_1.npy')):
        x=np.load(f);p.update({b+'Qx':x[0],b+'Qy':x[1],b+'e':x[2],b+'ph':x[3],b+'L':x[4]})
    x=np.load('cf6_fistR_head_1.npy');p.update(fRQx=x[0],fRQy=x[1],fRGx=x[2],fRGy=x[3],fRL=x[4])
    x=np.load('cf6_fistL_head_2.npy');p.update(fLQx=x[0],fLQy=x[1],fLGx=x[2],fLGy=x[3],fLL=x[4])
    for b,f in (('lL','rf_legL.npy'),('lR','rf_legR.npy')):
        x=np.load(f);p.update({b+'Qx':x[0],b+'Qy':x[1],b+'Gx':x[2],b+'Gy':x[3],b+'L':x[4]})
    x=np.load('br_2.npy');p.update(rWx=x[0],rWy=x[1],rA=x[2],rph=x[3])
    for j,b in enumerate(('bL','bR')):
        y=x[4+5*j:9+5*j];p.update({b+'Qx':y[0],b+'Qy':y[1],b+'Gx':y[2],b+'Gy':y[3],b+'L':y[4]})
    r=np.load('rock_GR.npy');p.update(kE=r[0],kPh=r[1],kL=r[2],kUx=r[3],kUy=r[4])
    import json as _j
    if __import__('os').path.exists('v3q.json'):
        old=_j.load(open('v3q.json'));p.update({k:v for k,v in old.items() if k in p and not k.startswith('fL') and not k.startswith('fR')})
    p.pop('rA',None);p.pop('rph',None)
    p.setdefault('gx',0.0);p.setdefault('gy',-57.0)
    if VARIANT[0]=='S':
        S=_j.load(open('/home/claude/mech/v3qS.json'));p.update({k:S[k] for k in S})
        for k in ('rWx','rWy','kE','kPh','kL','kUx','kUy','bLQx','bLQy','bLGx','bLGy','bLL','bRQx','bRQy','bRGx','bRGy','bRL','sd','sb','c3','A3','f3','yW'): p.pop(k,None)
    return p
P0=build_p0();KEYS=list(P0)
ARMS={'armL':('aL','GR','armL_t','armL_a'),'armR':('aR','GL','armR_t','armR_a')}
def pose_from(Pw,Pbody,ang): return np.r_[Pw-rot(ang)@Pbody,np.degrees(ang)]
def solve_link(piv,pb,Qb,G,L,refQ):
    Qw=ci(piv,np.linalg.norm(Qb-pb),G,L,refQ);a=np.arctan2(*(Qw-piv)[::-1])-np.arctan2(*(Qb-pb)[::-1]);return pose_from(piv,pb,a),Qw
def simulate(q):
    VIOL[0]=0.0;TR.clear();YLOW.clear();p=dict(zip(KEYS,q))
    GPOS['GL']=np.array([p['gx']-RG,p['gy']]);GPOS['GR']=np.array([p['gx']+RG,p['gy']])
    out={k:np.zeros((N,3)) for k in ('torso','head','armL','armR','fistL','fistR','braidL','braidR','legL','legR')};ex={'P':np.zeros((N,2)),'W':np.zeros((N,2)),'slot':np.zeros(N),'psi':np.zeros(N)}
    Pb=np.array([p['Pbx'],p['Pby']])
    for i in range(N):
        P=np.array([p['x0']+p['A1']*np.cos(t[i]+p['f1']),p['y0']+p['A2']*np.cos(2*t[i]+p['f2'])]);W=np.array([p['c3']+p['A3']*np.cos(t[i]+p['f3']),p['yW']]) if VARIANT[0]!='S' else P.copy()
        ex['P'][i]=P;ex['W'][i]=W
        if VARIANT[0]!='S':
            v=W-P;nv=np.linalg.norm(v);rr=p['sd']/nv;ex['slot'][i]=abs(rr);a=np.arctan2(v[1],v[0])-p['sb']+SG*np.arccos(np.clip(rr,-1,1))
        else:
            Bb=np.array([p['tBx'],p['tBy']]);Bw=ci(P,np.linalg.norm(Bb-Pb),np.array([p['tGx'],p['tGy']]),p['tL'],world('torso',Bb)[i])
            a=np.arctan2(*(Bw-P)[::-1])-np.arctan2(*(Bb-Pb)[::-1])
        out['torso'][i]=pose_from(P,Pb,a);To=out['torso'][i][:2];Rt=rot(a)
        # head
        hp=To+Rt@PIN['head_t'];G=P+np.array([p['hGx'],p['hGy']]);Qb=np.array([p['hQx'],p['hQy']])
        out['head'][i],_=solve_link(hp,PIN['head_h'],Qb,G,p['hL'],world('head',Qb)[i])
        Ho=out['head'][i];Rh=rot(np.radians(Ho[2]))
        for b,(k,g,pt,pa) in ARMS.items():
            piv=To+Rt@PIN[pt];Qb=np.array([p[k+'Qx'],p[k+'Qy']]);G=crank(g,p[k+'e'],p[k+'ph'],i)
            out[b][i],_=solve_link(piv,PIN[pa],Qb,G,p[k+'L'],world(b,Qb)[i])
        # fists
        A=out['armL'][i];piv=A[:2]+rot(np.radians(A[2]))@PIN['elL_a'];Qb=np.array([p['fLQx'],p['fLQy']]);G=Ho[:2]+Rh@np.array([p['fLGx'],p['fLGy']])
        out['fistL'][i],_=solve_link(piv,PIN['elL_f'],Qb,G,p['fLL'],world('fistL',Qb)[i])
        A=out['armR'][i];piv=A[:2]+rot(np.radians(A[2]))@PIN['elR_a'];Qb=np.array([p['fRQx'],p['fRQy']]);G=Ho[:2]+Rh@np.array([p['fRGx'],p['fRGy']])
        out['fistR'][i],_=solve_link(piv,PIN['elR_f'],Qb,G,p['fRL'],world('fistR',Qb)[i])
        # legs
        for b,k,pw,pbk in (('legL','lL','legL_w','legL_b'),('legR','lR','legR_w','legR_b')):
            Qb=np.array([p[k+'Qx'],p[k+'Qy']]);G=To+Rt@np.array([p[k+'Gx'],p[k+'Gy']])
            out[b][i],_=solve_link(PIN[pw],PIN[pbk],Qb,G,p[k+'L'],world(b,Qb)[i])
        # braids via rocker
        if VARIANT[0]=='S':
            for b,k,ph_,pb_ in (('braidL','bL','brL_h','brL_b'),('braidR','bR','brR_h','brR_b')):
                piv=Ho[:2]+Rh@PIN[ph_];a=np.radians(Ho[2]+p['s'+k]);out[b][i]=np.r_[piv-rot(a)@PIN[pb_],np.degrees(a)]
            continue
        Wr=np.array([p['rWx'],p['rWy']]);C=crank('GR',p['kE'],p['kPh'],i);u=np.array([p['kUx'],p['kUy']])
        ref=Wr+rot(ex['psi'][i-1] if i>0 else 0.0)@u
        Uw=ci(Wr,np.linalg.norm(u),C,p['kL'],ref);psi=np.arctan2(*(Uw-Wr)[::-1])-np.arctan2(u[1],u[0]);ex['psi'][i]=psi
        for b,k,ph_,pb_ in (('braidL','bL','brL_h','brL_b'),('braidR','bR','brR_h','brR_b')):
            piv=Ho[:2]+Rh@PIN[ph_];Qb=np.array([p[k+'Qx'],p[k+'Qy']]);G=Wr+rot(psi)@np.array([p[k+'Gx'],p[k+'Gy']])
            out[b][i],_=solve_link(piv,PIN[pb_],Qb,G,p[k+'L'],world(b,Qb)[i])
    return out,ex
EV={'torso':[[-12.9,24.5],[-12,-30],[12,-30],[0,0]],'head':[[0,0],[-6.9,-39.5],[20,10],[-25,10]],'fistL':[[0,0],[-3.8,-22.9]],'fistR':[[0,0],[12.2,-22.9]],
    'braidL':[[0,0],[26.8,44.8]],'braidR':[[0,0],[-28,44.8]],'legL':[[0,15],[0,40]],'legR':[[0,15],[0,40]],'armL':[[0,0],[40.8,0]],'armR':[[0,0],[46.1,0]]}
WT={'torso':1,'head':1.5,'fistL':1,'fistR':1,'braidL':0.6,'braidR':0.6,'legL':0.6,'legR':0.6,'armL':0.5,'armR':0.5}
def errors(out,ex,q):
    p=dict(zip(KEYS,q));r=[];rep={}
    for b,pts in EV.items():
        e=np.array([np.array([out[b][i,:2]+rot(np.radians(out[b][i,2]))@np.array(pt) for i in range(N)])-world(b,np.array(pt,float)) for pt in pts])
        r.append(WT[b]*e.ravel());rep[b]=(np.sqrt((e**2).sum(-1).mean()),np.linalg.norm(e,axis=-1).max())
    tr=np.array(TR);yl=np.array(YLOW)
    r.append([10*VIOL[0]]);r.append(60*np.maximum(0,TMIN-tr));r.append(6*np.maximum(0,-41.5-yl));_cs=p['gy']+p['A1']*np.sin(t+p['f1'])-(p['y0']+p['A2']*np.cos(2*t+p['f2']));_Py=p['y0']+p['A2']*np.cos(2*t+p['f2'])
    _lows=[p['gy']-2*p['aLe']-7.5,p['gy']-2*p['aRe']-7.5,p['gy']-p['A1']-4.1,p['gy']-p['A3']-4.1,_cs.min()+_Py.min()-4.1]+([p['gy']-2*p['kE']-7.5] if 'kE' in p else []);r.append([5*max(0,-41.5-v_) for v_ in _lows]);r.append(30*np.maximum(0,ex['slot']-0.85));r.append([5*max(0,p['gy']+16),5*max(0,-41.5-(p['gy']-16)),3*max(0,abs(p['gx'])-11)]+[3*max(0,p[k]-(RG-3.5)) for k in ('A1','aLe','aRe')]);r.append([5*max(0,p['yW']-35),5*max(0,20-p['yW']),5*max(0,14-np.hypot(p['kUx'],p['kUy'])),5*max(0,4-p['kE'])] if VARIANT[0]!='S' else [0])
    g=[3*max(0,8-p[k]) for k in KEYS if k.endswith('L') and k not in ('x0',)]
    g+=[3*max(0,p['aLe']+14-p['aLL']),3*max(0,p['aRe']+14-p['aRL'])]+([3*max(0,p['kE']+14-p['kL'])] if 'kE' in p else [])+[3*max(0,p[k]-13) for k in ('aLe','aRe')]+[3*max(0,1.5-p[k]) for k in ('aLe','aRe')]
    r.append(np.array(g));rep['viol']=(VIOL[0],0);rep['tmin/ylow']=(tr.min(),yl.min());rep['slot']=(ex['slot'].max(),0)
    return np.concatenate(r),rep
def angrep(out):
    return {b:np.abs((out[b][:,2]-D[b][:,2]+180)%360-180).max() for b in out}
if __name__=='__main__':
    q=np.array([P0[k] for k in KEYS],float);out,ex=simulate(q);r,rep=errors(out,ex,q)
    print('  '.join('%s %.2f/%.2f'%(k,*v) for k,v in rep.items()));print({k:round(v,2) for k,v in angrep(out).items()})

# ---------------- concealment penalties ----------------
from cover import lookup as _lookup
_Z=np.load('/home/claude/mech/sdf.npz');SDF={k:_Z[k] for k in ('ALL','MID','HEAD','DRESS','LENS','FISTL','FISTR','LEGS','BRAIDS')}
CW=[float(__import__('os').environ.get('CW','1.0'))]
def track(out,ex,p):
    """world trajectories of tracked points: name -> (N,2)"""
    def wb(b,pt): o=out[b];return np.array([o[i,:2]+rot(np.radians(o[i,2]))@np.asarray(pt,float) for i in range(N)])
    T={}
    P=ex['P'];T['P']=P;T['W']=ex['W'];T['hG']=P+np.array([p['hGx'],p['hGy']])
    T['hQ']=wb('head',[p['hQx'],p['hQy']]);T['fRQ']=wb('fistR',[p['fRQx'],p['fRQy']]);T['fRG']=wb('head',[p['fRGx'],p['fRGy']])
    T['fLQ']=wb('fistL',[p['fLQx'],p['fLQy']]);T['fLG']=wb('head',[p['fLGx'],p['fLGy']])
    T['aLQ']=wb('armL',[p['aLQx'],p['aLQy']]);T['aRQ']=wb('armR',[p['aRQx'],p['aRQy']])
    T['aLC']=np.array([crank('GR',p['aLe'],p['aLph'],i) for i in range(N)]);T['aRC']=np.array([crank('GL',p['aRe'],p['aRph'],i) for i in range(N)])
    T['lLQ']=wb('legL',[p['lLQx'],p['lLQy']]);T['lLG']=wb('torso',[p['lLGx'],p['lLGy']]);T['lRQ']=wb('legR',[p['lRQx'],p['lRQy']]);T['lRG']=wb('torso',[p['lRGx'],p['lRGy']])
    Wr=np.array([p['rWx'],p['rWy']]);ps=ex['psi']
    T['bLG']=np.array([Wr+rot(ps[i])@np.array([p['bLGx'],p['bLGy']]) for i in range(N)]);T['bRG']=np.array([Wr+rot(ps[i])@np.array([p['bRGx'],p['bRGy']]) for i in range(N)])
    T['bLQ']=wb('braidL',[p['bLQx'],p['bLQy']]);T['bRQ']=wb('braidR',[p['bRQx'],p['bRQy']])
    T['kU']=np.array([Wr+rot(ps[i])@np.array([p['kUx'],p['kUy']]) for i in range(N)]);T['kC']=np.array([crank('GR',p['kE'],p['kPh'],i) for i in range(N)])
    T['Wr']=np.tile(Wr,(N,1))
    return T
SEGS={'ALL':[('hG','hQ'),('aLC','aLQ'),('aRC','aRQ'),('lLQ','lLG'),('lRQ','lRG'),('bLG','bLQ'),('bRG','bRQ'),('kC','kU'),('Wr','bLG'),('Wr','bRG'),('Wr','kU'),('P','hG'),('P','W')],
      'MID':[('fRQ','fRG'),('fLQ','fLG')]}
PTS={'MID':['hQ','fRG','fLG','aLQ','aRQ'],'ALL':['P','W','hG','lLG','lRG','bLG','bRG','kU','Wr']}
OUTS={'BRAIDS':['P','W','hQ','aLQ','aRQ','lLG','lRG'],'HEAD':['fRQ','fLQ'],'DRESS':['fRQ','fLQ'],'LENS':['fRQ','fLQ']}
INS={'FISTR':['fRQ'],'FISTL':['fLQ']}
def conceal(out,ex,p,margin=2.0):
    if VARIANT[0]=='S': return np.zeros(1)
    T=track(out,ex,p);r=[]
    def q(fld,pts,mode,m):
        F=SDF[fld];A=np.stack([T[k] for k in pts],1)  # N,k,2
        sd=np.array([_lookup(F,i,A[i]) for i in range(N)])
        return (np.maximum(0,sd+m) if mode=='in' else np.maximum(0,m-sd)).ravel()
    for fld,pts in PTS.items(): r.append(q(fld,pts,'in',margin))
    for fld,segs in SEGS.items():
        for s in (0.2,0.4,0.6,0.8):
            nm=[];
            for a,b in segs: T['_%s_%s_%g'%(a,b,s)]=T[a]+(T[b]-T[a])*s;nm.append('_%s_%s_%g'%(a,b,s))
            r.append(q(fld,nm,'in',1.0))
    for fld,pts in OUTS.items(): r.append(q(fld,pts,'out',margin))
    for fld,pts in INS.items(): r.append(q(fld,pts,'in',margin))
    # clearance between armL lever (shL->aLQ) and leg R link torso pin
    shL=np.array([out['torso'][i,:2]+rot(np.radians(out['torso'][i,2]))@PIN['armL_t'] for i in range(N)])
    A=shL;B=T['aLQ'];Pq=T['lRG'];ab=B-A;tt=np.clip(((Pq-A)*ab).sum(1)/(ab*ab).sum(1),0,1);dseg=np.linalg.norm(Pq-(A+ab*tt[:,None]),axis=1)
    r.append(2*np.maximum(0,10-dseg))
    def dsegs(Pq,A,B):
        ab=B-A;tt=np.clip(((Pq-A)*ab).sum(1)/np.maximum((ab*ab).sum(1),1e-9),0,1);return np.linalg.norm(Pq-(A+ab*tt[:,None]),axis=1)
    Pp=T['P']
    for a_,b_ in (('lLQ','lLG'),('lRQ','lRG')): r.append(2*np.maximum(0,9-dsegs(Pp,T[a_],T[b_])))
    for piv,q_ in ((PIN['legL_w'],'lLQ'),(PIN['legR_w'],'lRQ')): r.append(2*np.maximum(0,9-dsegs(Pp,np.tile(piv,(N,1)),T[q_])))
    r.append(5*np.maximum(0,16-T['P'][:,1]))
    if 'bLGx' in p: r.append([10*np.hypot(p['bLGx']-p['bRGx'],p['bLGy']-p['bRGy'])])   # both braid links on one rocker pin
    return CW[0]*np.concatenate(r)
_errors_base=errors
def errors(out,ex,q):
    r,rep=_errors_base(out,ex,q);c=conceal(out,ex,dict(zip(KEYS,q)));rep['conceal']=(np.abs(c).sum(),np.abs(c).max());return np.r_[r,c],rep
