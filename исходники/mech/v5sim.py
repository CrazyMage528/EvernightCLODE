# v5 "design-first": central main gear (x=0) with crank pin K1 (bar yoke), crank pin K2 (spine slot -> torso tilt),
# 2-lobe cam (carriage rests on it -> pelvis bounce), crank pin K3 (braid push-rod).
# Every other part = one plate + pivot + ONE pin in an arc groove of a neighbour; the groove is always in the part that is in front
# (blind groove on its back face) or in an art-less mechanism part.
import sys,os,json;sys.path.insert(0,'/home/claude/mech')
import numpy as np
import v3sim as V
from load import D,N,t,world,local
from cover import lookup as _lookup
rot=V.rot;ci=V.ci;PIN=V.PIN;pose_from=V.pose_from;solve_link=V.solve_link
D['braidR']=D['braidRm']
# LEGFIX: left leg target = the art reference legLg (it slides sideways vs the author's legL so the thigh never shows beside the skirt);
# reproduced by a rigid leg with a moved pivot (legfix.py): pivot c (world), body frame centred on the pivot, angle th
LEGFIX=os.environ.get('LEGFIX','0')=='1'
LEGOFF=(1.56,0.2)            # legLg art frame origin in the legL body frame
if LEGFIX:
    _lf=json.load(open('/home/claude/mech/legfix.json'));_c=np.array(_lf['c']);_p0=np.array(_lf['p0']);_th=np.array(_lf['th'])
    _old=np.array(D['legL'])
    def _tonew(pt):            # old legL-local point -> new legL-local point (same physical point on the art)
        return np.asarray(pt,float)-np.array([1.56,0.2])-_p0
    V.EV['legL']=[list(_tonew(pt)) for pt in V.EV['legL']]
    D['legL']=np.c_[np.tile(_c,(N,1)),_th]
    PIN['legL_w']=_c.copy()
    LEGOFF=tuple((-_p0).tolist())
# FISTPIV: the fist pivot moved from the author's elbow (outside the fist art) to a point inside the fist art, clear of head/dress/collar
FISTPIV=os.environ.get('FISTPIV','0')=='1'
if FISTPIV:
    _fp=json.load(open('/home/claude/mech/fistpiv.json'))
    PIN['elL_f']=np.array(_fp['fistL']['f']);PIN['elL_a']=np.array(_fp['fistL']['a']);PIN['elR_f']=np.array(_fp['fistR']['f']);PIN['elR_a']=np.array(_fp['fistR']['a'])
HOLD={'head':'car','armL':'bar','armR':'bar','fistL':'head','fistR':'head','legL':'torso','legR':'torso','braidL':'rod','braidR':'rod'}
# which side carries the pin: A = pin on the child, groove in the holder; B = pin on the holder, groove in the child
ORIENT={'head':'A','armL':'A','armR':'A','fistL':'B','fistR':'B','legL':'A','legR':'A','braidL':'A','braidR':'A'}
if os.environ.get('V5ORIENT'): ORIENT.update(json.loads(os.environ['V5ORIENT']))
if os.environ.get('V5HOLD'): HOLD.update(json.loads(os.environ['V5HOLD']))
PREF={'head':'h','armL':'aL','armR':'aR','fistL':'fL','fistR':'fR','legL':'lL','legR':'lR','braidL':'bL','braidR':'bR'}
PIVK={'head':'head_h','armL':'armL_a','armR':'armR_a','fistL':'elL_f','fistR':'elR_f','legL':'legL_b','legR':'legR_b','braidL':'brL_b','braidR':'brR_b'}
QF=os.environ.get('V5Q','/home/claude/mech/v5q.json')
def p0():
    if os.path.exists(QF): return json.load(open(QF))
    Q=json.load(open('/home/claude/mech/v4q_final_kin.json'))
    p={k:Q[k] for k in ('Pbx','Pby','x0','A1','f1','y0','A2','f2','A2b','f2b','gy','A3','f3','sd','sb')}
    p.update(gx=0.0,e3=8.0,f4=0.0,gdx=0.0,gdy=60.0,rsd=0.0,rb0=0.0)
    for c,k in PREF.items():
        for s in ('Qx','Qy','Gx','Gy','L'): p[k+s]=Q.get(k+s,10.0)
    return p
P0=p0();KEYS=list(P0)
MIRF=os.environ.get('MIRF','1')=='1'
def mirror(p):
    p=dict(p)
    p['lRQx']=-p['lLQx'];p['lRQy']=p['lLQy']                                   # legs: pin on the leg, mirrored
    if MIRF:
        dl=np.array([p['fLQx'],p['fLQy']])-PIN['elL_f'];q=PIN['elR_f']+np.array([-dl[0],dl[1]]);p['fRQx'],p['fRQy']=q   # fists: groove centre (Q) mirrored
        p['fRL']=p['fLL']                                                           # and the same groove radius
    return p
MIRRORED=['lRQx','lRQy']+(['fRQx','fRQy','fRL'] if MIRF else [])
def frame_pose(name,out,ex,i):
    if name=='car': return np.r_[ex['P'][i],0.0]
    if name=='bar': return np.r_[ex['P'][i][0],0.0,0.0]
    if name=='rod': return np.r_[ex['K3'][i],np.degrees(ex['psi'][i])]
    if name=='world': return np.zeros(3)
    if name=='torsoB': return out['torso'][i]      # torso back plate (spine side, behind the panel)
    return out[name][i]
def to_world(pose,pt): return pose[:2]+rot(np.radians(pose[2]))@np.asarray(pt)
def simulate(q):
    V.VIOL[0]=0.0;V.TR.clear();V.YLOW.clear();p=mirror(dict(zip(KEYS,q)))
    out={k:np.zeros((N,3)) for k in ('torso','head','armL','armR','fistL','fistR','braidL','braidR','legL','legR')}
    ex={'P':np.zeros((N,2)),'W':np.zeros((N,2)),'slot':np.zeros(N)}
    Pb=np.array([p['Pbx'],p['Pby']]);O=np.array([p['gx'],p['gy']])
    Px=p['x0']+p['A1']*np.cos(t+p['f1']);Py=p['y0']+p['A2']*np.cos(2*t+p['f2'])+p['A2b']*np.cos(t+p['f2b'])
    ex['P']=np.c_[Px,Py]
    # braid push-rod: ring on crank pin K3, passes through a guide pin on the mast (bar frame point gd)
    K3=O[None]+p['e3']*np.c_[np.cos(t+p['f4']),np.sin(t+p['f4'])];Gd=np.c_[Px+p['gdx'],np.full(N,p['gdy'])];vk=Gd-K3;nk=np.linalg.norm(vk,axis=1)
    ex['K3']=K3;ex['Gd']=Gd;ex['rslot']=np.abs(p['rsd'])/nk;ex['psi']=np.arctan2(vk[:,1],vk[:,0])-p['rb0']+np.arcsin(np.clip(p['rsd']/nk,-1,1))
    for i in range(N):
        P=ex['P'][i];W=O+p['A3']*np.array([np.cos(t[i]+p['f3']),np.sin(t[i]+p['f3'])]);ex['W'][i]=W
        v=W-P;nv=np.linalg.norm(v);rr=p['sd']/nv;ex['slot'][i]=abs(rr);a=np.arctan2(v[1],v[0])-p['sb']+V.SG*np.arccos(np.clip(rr,-1,1))
        out['torso'][i]=pose_from(P,Pb,a)
        def child(c,parent_pose,pv_parent,pv_child):
            k=PREF[c];piv=to_world(parent_pose,pv_parent);Qb=np.array([p[k+'Qx'],p[k+'Qy']])
            G=to_world(frame_pose(HOLD[c],out,ex,i),[p[k+'Gx'],p[k+'Gy']])
            out[c][i],_=solve_link(piv,pv_child,Qb,G,p[k+'L'],world(c,Qb)[i])
        To=out['torso'][i]
        child('head',To,PIN['head_t'],PIN['head_h'])
        for c,pt,pa in (('armL','armL_t','armL_a'),('armR','armR_t','armR_a')): child(c,To,PIN[pt],PIN[pa])
        child('fistL',out['armL'][i],PIN['elL_a'],PIN['elL_f']);child('fistR',out['armR'][i],PIN['elR_a'],PIN['elR_f'])
        for c,pw,pb in (('legL','legL_w','legL_b'),('legR','legR_w','legR_b')): child(c,np.zeros(3),PIN[pw],PIN[pb])
        Ho=out['head'][i]
        for c,ph_,pb_ in (('braidL','brL_h','brL_b'),('braidR','brR_h','brR_b')): child(c,Ho,PIN[ph_],PIN[pb_])
    return out,ex
EV=V.EV;WT=dict(V.WT)
RG=19.0
VISW=float(os.environ.get('VISW','1'))
# ---------------- layer-aware concealment ----------------
_Z4=np.load(os.environ.get('SDF4','/home/claude/mech/sdf4.npz'));SD4={k:_Z4[k] for k in _Z4.files}
def sd4(g,i,P): return _lookup(SD4[g],i,np.atleast_2d(P))
CHILDC={'head':'BACKLEVER','armL':'BACKLEVER','armR':'NAKL','fistL':'FISTL','fistR':'FISTR','legL':'TORSO','legR':'TORSO','braidL':'BRAIDS','braidR':'BRAIDS'}
HOLDC={'car':'ALL','bar':'ALL','rod':'ALL','head':'HEAD','torso':'TORSO','torsoB':'ALL'}
FISTBACK=os.environ.get('FISTBACK','0')=='1'
FISTPIN=os.environ.get('FISTPIN','0')=='1'   # pin on the fist goes back beside the head (crossing no art plate) into a groove of the head back lever
_ZO=np.load('/home/claude/mech/sdf.npz');SDO={k:_ZO[k] for k in ('HEAD','LENS','DRESS')}   # fist keyed on the elbow axle; coupling done by a small lever behind (fist back lever <-> head back lever)
CW=[float(os.environ.get('CW','1'))];MPIN=3.5;MSLOT=3.5;MBAR=3.5
MSLOTC={'fistL':float(os.environ.get('MSF','3.5')),'fistR':float(os.environ.get('MSF','3.5'))}
MPINC={'fistL':float(os.environ.get('MPF','3.5')),'fistR':float(os.environ.get('MPF','3.5'))}
def feature_paths(c,out,ex,p):
    """pin world path and groove sample points (world, per frame) for coupling c with its orientation"""
    k=PREF[c];h=HOLD[c];Qb=[p[k+'Qx'],p[k+'Qy']];Gb=[p[k+'Gx'],p[k+'Gy']]
    Qw=np.array([to_world(out[c][i],Qb) for i in range(N)]);hp=[frame_pose(h,out,ex,i) for i in range(N)];Gw=np.array([to_world(hp[i],Gb) for i in range(N)])
    if FISTPIN and c in ('fistL','fistR'):
        pin=Qw;fr=hp;pg='FIST'+c[-1];gg='ALL'
    elif FISTBACK and c in ('fistL','fistR'):
        if ORIENT[c]=='A': pin=Qw;fr=hp
        else: pin=Gw;fr=list(out[c])
        pg=gg='BACKLEVER'
    elif ORIENT[c]=='A': pin=Qw;fr=hp;pg=CHILDC[c] if c not in ('legL','legR') else 'TORSO';gg=HOLDC[h]
    else: pin=Gw;fr=list(out[c]);pg=CHILDC[c];gg=CHILDC[c]
    L_=np.array([rot(-np.radians(fr[i][2]))@(pin[i]-fr[i][:2]) for i in range(N)])
    a0=np.arctan2(*(L_[0]-(np.array(Gb) if ORIENT[c]=='A' else np.array(Qb)))[::-1])
    order=np.argsort(L_[:,0]+1e-3*L_[:,1]);idx=np.linspace(0,N-1,6).astype(int);samp=L_[order][idx]
    return pin,samp,fr,pg,gg,L_
def conceal(out,ex,p):
    r=[]
    for c in PREF:
        pin,samp,fr,pg,gg,L_=feature_paths(c,out,ex,p)
        r.append(np.maximum(0,np.array([sd4(pg,i,pin[i])[0] for i in range(0,N,2)])+MPINC.get(c,MPIN)))
        for i in range(0,N,3): r.append(np.maximum(0,sd4(gg,i,np.array([to_world(fr[i],s_) for s_ in samp]))+MSLOTC.get(c,MSLOT)))
    for c in ('legL','legR'):
        if HOLD[c] in ('car','bar','rod','torsoB'):   # leg pin passes the fixed back panel: its slot there = the whole pin path, must stay covered (box/legs/torso) every frame
            pin,samp,fr,pg,gg,L_=feature_paths(c,out,ex,p);sub=pin[::4]
            for i in range(0,N,3): r.append(np.maximum(0,sd4('LEGS',i,sub)+MSLOT))
    if FISTPIN:
        for c,k in (('fistL','fL'),('fistR','fR')):
            Qw=np.array([to_world(out[c][i],[p[k+'Qx'],p[k+'Qy']]) for i in range(N)])
            for g_ in ('HEAD','LENS','DRESS'): r.append(np.maximum(0,2.5-np.array([_lookup(SDO[g_],i,Qw[i:i+1])[0] for i in range(0,N,2)])))
    if FISTBACK:
        # the keyed elbow axle runs straight back; it must stay clear of the head, lens and dress plates (then no slot is cut in any art plate)
        for sd_,el in (('L','elL_a'),('R','elR_a')):
            E=np.array([to_world(out['arm'+sd_][i],PIN[el]) for i in range(N)])
            for g_ in (('HEAD','DRESS') if sd_=='L' else ('HEAD','LENS','DRESS')): r.append(np.maximum(0,3.0-np.array([_lookup(SDO[g_],i,E[i:i+1])[0] for i in range(0,N,2)])))
    for i in range(0,N,3):
        P=ex['P'][i];W=ex['W'][i];r.append(np.maximum(0,sd4('TORSO',i,np.array([P+(W-P)*s for s in (0.25,0.5,0.75)]))+MBAR))
        K=ex['K3'][i];G=ex['Gd'][i];r.append(np.maximum(0,sd4('ALL',i,np.array([K+(G-K)*s for s in (0.2,0.4,0.6,0.8,1.0)]))+MBAR))
    return np.concatenate([np.ravel(z) for z in r])
# ---------------- design rules ----------------
LEVMAX={'head':int(os.environ.get('LEVH','25')),'armL':28,'armR':28,'fistL':30,'fistR':30,'legL':int(os.environ.get('LEVL','45')),'legR':int(os.environ.get('LEVL','45')),'braidL':30,'braidR':30}
def rules(out,ex,p):
    r=[]
    for c,k in PREF.items():
        K=PIN[PIVK[c]];lev=np.hypot(p[k+'Qx']-K[0],p[k+'Qy']-K[1])
        r.append(3*max(0,lev-LEVMAX[c]));r.append(20*max(0,10-p[k+'L']));r.append(0.3*max(0,p[k+'L']-150))
        pin,samp,fr,pg,gg,L_=feature_paths(c,out,ex,p);trav=np.ptp(L_,0).max();r.append(1.0*max(0,trav-25))
    # legs must not cross: left leg pin stays left of the centre, right leg pin right
    QL=np.array([to_world(out['legL'][i],[p['lLQx'],p['lLQy']]) for i in range(N)]);QR=np.array([to_world(out['legR'][i],[p['lRQx'],p['lRQy']]) for i in range(N)])
    if os.environ.get('NOCROSS','0')=='1': r.append(np.maximum(0,QL[:,0]+3).max()*3);r.append(np.maximum(0,3-QR[:,0]).max()*3)
    # crank radii, push-rod length
    r+=[3*max(0,p[k]-(RG-3.0)) for k in ('A1','A3','e3')]+[20*max(0,4-p['e3'])]
    r.append(5*max(0,40-np.linalg.norm(ex['Gd']-ex['K3'],axis=1).min()))
    r.append(20*np.maximum(0,ex['rslot']-0.6).max())
    # cam: flat follower needs a convex 2-lobe profile: r0 > 3*A2 (r0 = 15)
    r.append(5*max(0,3*abs(p['A2'])+abs(p['A2b'])-14.5))
    return np.array(r,float)
# thigh points: leg-art outline points that sit near the skirt hem (author poses); our leg must sit in the skirt exactly as the author's does
LEGREL=float(os.environ.get('LEGREL','0'))
def _thigh_pts():
    from artsil import SIL as _S
    from shapely.geometry import Point as _Pt
    from shapely import affinity as _af
    res={}
    for n,c,off in (('лист_нога_Л','legL',LEGOFF),('лист_нога_П','legR',(0,0))):
        pg=_S[n][1];pts=np.array(pg.exterior.coords)[:-1]
        # resample outline densely
        ring=pg.exterior;L=ring.length;pts=np.array([ring.interpolate(s).coords[0] for s in np.linspace(0,L,120,endpoint=False)])+np.array(off)
        dr=_S['p_платье_wb'][1];keep=[]
        for pt in pts:
            ok=False
            for i in range(0,N,3):
                w=D[c][i,:2]+rot(np.radians(D[c][i,2]))@pt
                if w[1]<-8: continue
                tl=rot(-np.radians(D['torso'][i,2]))@(w-D['torso'][i,:2])
                if dr.exterior.distance(_Pt(*tl))<6: ok=True;break
            if ok: keep.append(pt)
        res[c]=np.array(keep)
    return res
THIGH=_thigh_pts() if LEGREL>0 else {}
def legrel_res(out):
    r=[]
    for c,pts in THIGH.items():
        for pt in pts[::2]:
            wo=np.array([out[c][i,:2]+rot(np.radians(out[c][i,2]))@pt for i in range(N)]);wa=np.array([D[c][i,:2]+rot(np.radians(D[c][i,2]))@pt for i in range(N)])
            ro=np.array([rot(-np.radians(out['torso'][i,2]))@(wo[i]-out['torso'][i,:2]) for i in range(N)]);ra=np.array([rot(-np.radians(D['torso'][i,2]))@(wa[i]-D['torso'][i,:2]) for i in range(N)])
            r.append(LEGREL*(ro-ra).ravel())
    return np.concatenate(r) if r else np.zeros(0)
def errors(out,ex,q):
    p=mirror(dict(zip(KEYS,q)));r=[];rep={}
    for b,pts in EV.items():
        e=np.array([np.array([out[b][i,:2]+rot(np.radians(out[b][i,2]))@np.array(pt) for i in range(N)])-world(b,np.array(pt,float)) for pt in pts])
        r.append(WT[b]*e.ravel());rep[b]=(np.sqrt((e**2).sum(-1).mean()),np.linalg.norm(e,axis=-1).max())
    W_=lambda a:(a+180)%360-180
    for sd_ in ('L','R'):
        eb=W_(W_(out['fist'+sd_][:,2]-out['arm'+sd_][:,2])-W_(D['fist'+sd_][:,2]-D['arm'+sd_][:,2]));r.append(VISW*0.8*eb)
    spr=W_((out['legL'][:,2]-out['legR'][:,2])-(D['legL'][:,2]-D['legR'][:,2]));r.append(VISW*1.0*spr)
    if LEGREL>0: lr=legrel_res(out);r.append(lr);rep['thigh']=(np.sqrt((lr**2).mean())/LEGREL,np.abs(lr).max()/LEGREL)
    tr=np.array(V.TR)
    r.append([10*V.VIOL[0]]);r.append(40*np.maximum(0,0.40-tr));r.append(30*np.maximum(0,ex['slot']-0.85))
    ru=rules(out,ex,p);r.append(ru);co=CW[0]*conceal(out,ex,p);r.append(co)
    rep['viol']=(V.VIOL[0],0);rep['tmin']=(tr.min(),0);rep['rules']=(np.abs(ru).sum(),np.abs(ru).max());rep['conceal']=(np.abs(co).sum()/max(CW[0],1e-9),np.abs(co).max()/max(CW[0],1e-9))
    return np.concatenate([np.ravel(x) for x in r]),rep
def angrep(out): return {b:round(float(np.abs((out[b][:,2]-D[b][:,2]+180)%360-180).max()),2) for b in out}
def report(q,tag=''):
    out,ex=simulate(q);e,rep=errors(out,ex,q)
    print(tag,'  '.join('%s %.2f/%.2f'%(k,*v) for k,v in rep.items()));print('   angles',angrep(out));return out,ex,rep
if __name__=='__main__':
    q=np.array([P0[k] for k in KEYS],float);report(q)
