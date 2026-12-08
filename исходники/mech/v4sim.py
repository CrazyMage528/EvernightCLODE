# v4 "compact": one main gear (crank pin K1 -> horizontal bar, groove cam -> carriage, crank pin K2 -> torso tilt slot),
# every other part = one plate with a pivot + one pin riding in an ARC SLOT of a neighbour (no separate links/rods/rockers).
# The arc slot is kinematically a link: pin Q on the child, slot centre G fixed in the slot-holder frame, radius L.
import sys,os,json;sys.path.insert(0,'/home/claude/mech')
import numpy as np
import v3sim as V
from load import D,N,t,world,local
rot=V.rot;ci=V.ci;PIN=V.PIN;pose_from=V.pose_from;solve_link=V.solve_link
D['braidR']=D['braidRm']
# slot holder for each child coupling (frame in which the slot is cut)
HOLD={'head':'car','armL':'bar','armR':'bar','fistL':'head','fistR':'head','legL':'torso','legR':'torso','braidL':'rock','braidR':'rock'}
if os.environ.get('V4HOLD'): HOLD.update(json.loads(os.environ['V4HOLD']))
PREF={'head':'h','armL':'aL','armR':'aR','fistL':'fL','fistR':'fR','legL':'lL','legR':'lR','braidL':'bL','braidR':'bR'}
GDIR=1
def p0():
    Q=json.load(open('/home/claude/mech/v3q.json'))
    p={k:Q[k] for k in ('Pbx','Pby','x0','A1','f1','y0','A2','f2','sd','sb','A3','f3','gx','gy')}
    p.update(A2b=0.0,f2b=0.0,rRx=15.0,rRy=21.5,e3=10.6,f4=-0.5,rsd=8.0,rb0=3.3)
    for c in ('head','fistL','fistR','legL','legR'):
        k=PREF[c];p.update({k+'Qx':Q[k+'Qx'],k+'Qy':Q[k+'Qy'],k+'Gx':Q[k+'Gx'],k+'Gy':Q[k+'Gy'],k+'L':Q[k+'L']})
    for c in ('armL','armR','braidL','braidR'):
        k=PREF[c];p.update({k+'Qx':30.0,k+'Qy':0.0,k+'Gx':0.0,k+'Gy':0.0,k+'L':30.0})
    if os.path.exists('/home/claude/mech/v4q.json'):
        old=json.load(open('/home/claude/mech/v4q.json'));p.update({k:v for k,v in old.items() if k in p})
    return p
SYM=os.environ.get('SYM','0')=='1'
SYMSET=set(os.environ.get('SYMSET','a,f,l,b').split(','))
def p0_sym(p):
    if SYM and 'a' in SYMSET: p.setdefault('elE',43.45)
    return p
P0=p0_sym(p0());KEYS=list(P0)
def mirror_pairs(p):
    """R side = mirror copy of L side (same printed part flipped)"""
    if not SYM: return p
    p=dict(p)
    # arm levers: frames have x along the lever (elbow on +x) -> mirror is (x,y)->(x,-y)
    if 'a' in SYMSET: p['aRQx']=p['aLQx'];p['aRQy']=-p['aLQy']
    # fists: frames ~ x right / y up -> mirror about the vertical through the elbow hole
    if 'f' in SYMSET: dl=np.array([p['fLQx'],p['fLQy']])-PIN['elL_f'];q=PIN['elR_f']+np.array([-dl[0],dl[1]]);p['fRQx'],p['fRQy']=q
    # legs: pivot at the frame origin, x right / y up
    if 'l' in SYMSET: p['lRQx']=-p['lLQx'];p['lRQy']=p['lLQy']
    # braids: mirrored art frames
    if 'b' in SYMSET: dl=np.array([p['bLQx'],p['bLQy']])-PIN['brL_b'];q=PIN['brR_b']+np.array([-dl[0],dl[1]]);p['bRQx'],p['bRQy']=q
    return p
MIRRORED=[x for s_,x in (('a','aRQx'),('a','aRQy'),('f','fRQx'),('f','fRQy'),('l','lRQx'),('l','lRQy'),('b','bRQx'),('b','bRQy')) if s_ in SYMSET]
def frame_pose(name,out,ex,i):
    if name=='car': return np.r_[ex['P'][i],0.0]
    if name=='bar': return np.r_[ex['P'][i][0],0.0,0.0]
    if name=='world': return np.zeros(3)
    if name=='rock': return np.r_[ex['R0'],np.degrees(ex['psi'][i])]
    return out[name][i]
def to_world(pose,pt): return pose[:2]+rot(np.radians(pose[2]))@np.asarray(pt)
def simulate(q):
    V.VIOL[0]=0.0;V.TR.clear();V.YLOW.clear();p=mirror_pairs(dict(zip(KEYS,q)))
    elA={'L':np.array([p['elE'],0.0]),'R':np.array([p['elE'],0.0])} if (SYM and 'a' in SYMSET) else {'L':PIN['elL_a'],'R':PIN['elR_a']}
    out={k:np.zeros((N,3)) for k in ('torso','head','armL','armR','fistL','fistR','braidL','braidR','legL','legR')}
    ex={'P':np.zeros((N,2)),'W':np.zeros((N,2)),'slot':np.zeros(N)}
    Pb=np.array([p['Pbx'],p['Pby']]);O=np.array([p['gx'],p['gy']])
    # braid rocker: fixed pivot R0, oscillating slot driven by crank pin K3 on the main gear
    R0=np.array([p['rRx'],p['rRy']]);K3=O[None]+p['e3']*np.c_[np.cos(t+p['f4']),GDIR*np.sin(t+p['f4'])];vk=K3-R0;nk=np.linalg.norm(vk,axis=1)
    ex['R0']=R0;ex['K3']=K3;ex['rslot']=np.abs(p['rsd'])/nk;ex['psi']=np.arctan2(vk[:,1],vk[:,0])-p['rb0']+np.arcsin(np.clip(p['rsd']/nk,-1,1))
    for i in range(N):
        P=np.array([p['x0']+p['A1']*np.cos(t[i]+p['f1']),p['y0']+p['A2']*np.cos(2*t[i]+p['f2'])+p['A2b']*np.cos(t[i]+p['f2b'])])
        W=O+p['A3']*np.array([np.cos(t[i]+p['f3']),GDIR*np.sin(t[i]+p['f3'])])
        ex['P'][i]=P;ex['W'][i]=W
        v=W-P;nv=np.linalg.norm(v);rr=p['sd']/nv;ex['slot'][i]=abs(rr);a=np.arctan2(v[1],v[0])-p['sb']+V.SG*np.arccos(np.clip(rr,-1,1))
        out['torso'][i]=pose_from(P,Pb,a)
        def child(c,parent_pose,pv_parent,pv_child):
            k=PREF[c];piv=to_world(parent_pose,pv_parent);Qb=np.array([p[k+'Qx'],p[k+'Qy']])
            G=to_world(frame_pose(HOLD[c],out,ex,i),[p[k+'Gx'],p[k+'Gy']])
            out[c][i],_=solve_link(piv,pv_child,Qb,G,p[k+'L'],world(c,Qb)[i])
        To=out['torso'][i]
        child('head',To,PIN['head_t'],PIN['head_h'])
        for c,pt,pa in (('armL','armL_t','armL_a'),('armR','armR_t','armR_a')): child(c,To,PIN[pt],PIN[pa])
        child('fistL',out['armL'][i],elA['L'],PIN['elL_f']);child('fistR',out['armR'][i],elA['R'],PIN['elR_f'])
        for c,pw,pb in (('legL','legL_w','legL_b'),('legR','legR_w','legR_b')): child(c,np.zeros(3),PIN[pw],PIN[pb])
        Ho=out['head'][i]
        for c,ph_,pb_ in (('braidL','brL_h','brL_b'),('braidR','brR_h','brR_b')): child(c,Ho,PIN[ph_],PIN[pb_])
    return out,ex
EV=V.EV;WT=V.WT
RG=19.0   # main gear 38z m1
def errors(out,ex,q):
    p=dict(zip(KEYS,q));r=[];rep={}
    for b,pts in EV.items():
        e=np.array([np.array([out[b][i,:2]+rot(np.radians(out[b][i,2]))@np.array(pt) for i in range(N)])-world(b,np.array(pt,float)) for pt in pts])
        r.append(WT[b]*e.ravel());rep[b]=(np.sqrt((e**2).sum(-1).mean()),np.linalg.norm(e,axis=-1).max())
    tr=np.array(V.TR)
    r.append([10*V.VIOL[0]]);r.append(40*np.maximum(0,0.40-tr));r.append(30*np.maximum(0,ex['slot']-0.85))
    r.append([3*max(0,p[k]-(RG-3.0)) for k in ('A1','A3')]+[3*max(0,np.hypot(p['A2'],p['A2b'])*1.0-9)])
    # arc slots: radius >= 8 mm
    r.append([20*max(0,10-p[PREF[c]+'L']) for c in PREF]);r.append(20*np.maximum(0,ex['rslot']-0.8));r.append([3*max(0,p['e3']-(RG-3.0)),3*max(0,abs(p['rRx'])-15),20*max(0,4-p['e3']),5*max(0,20-ex['rslot'].size*0+np.linalg.norm(ex['K3']-ex['R0'],axis=1).min())])
    rep['viol']=(V.VIOL[0],0);rep['tmin']=(tr.min(),0);rep['slot']=(ex['slot'].max(),0)
    return np.concatenate([np.ravel(x) for x in r]),rep
def angrep(out): return {b:np.abs((out[b][:,2]-D[b][:,2]+180)%360-180).max() for b in out}
def travel(out,ex,q):
    """pin travel (mm) in the slot-holder frame for each child coupling"""
    p=mirror_pairs(dict(zip(KEYS,q)));res={}
    for c,k in PREF.items():
        Qw=np.array([to_world(out[c][i],[p[k+'Qx'],p[k+'Qy']]) for i in range(N)])
        Ql=np.array([np.linalg.inv(rot(np.radians(frame_pose(HOLD[c],out,ex,i)[2])))@(Qw[i]-frame_pose(HOLD[c],out,ex,i)[:2]) for i in range(N)])
        res[c]=(np.ptp(Ql,0).max(),p[k+'L'])
    return res
if __name__=='__main__':
    q=np.array([P0[k] for k in KEYS],float);out,ex=simulate(q);r,rep=errors(out,ex,q)
    print('  '.join('%s %.2f/%.2f'%(k,*v) for k,v in rep.items()));print({k:round(v,2) for k,v in angrep(out).items()})

# ---------------- concealment: pins, slots, rocker, spine must stay hidden ----------------
from cover import lookup as _lookup
_Z=np.load('/home/claude/mech/sdf.npz')
_ALL=_Z['ALL']
_ARTS=np.minimum.reduce([_Z[k] for k in ('HEAD','DRESS','LENS','FISTL','FISTR','LEGS','BRAIDS','NAKL','FISTC')])
def _boxsd(P):
    P=np.atleast_2d(P);dx=np.maximum(np.abs(P[:,0])-62,0);dy=np.maximum(np.maximum(-44-P[:,1],P[:,1]+10),0)
    inside=(np.abs(P[:,0])<=62)&(P[:,1]>=-44)&(P[:,1]<=-10)
    din=-np.minimum.reduce([62-np.abs(P[:,0]),P[:,1]+44,-10-P[:,1]])
    return np.where(inside,din,np.hypot(dx,dy))
def front_sd(i,P): return np.minimum(_lookup(_ARTS,i,P),_boxsd(P))
def back_sd(i,P): return _lookup(_ALL,i,P)
BACKH={'bar','rock','car','world'}
CW=[float(os.environ.get('CW','0'))]
ORIENT={}
FORCE=json.loads(os.environ.get('FORCE','{}'))
MPIN=float(os.environ.get('MPIN','4.5'));MSLOT=float(os.environ.get('MSLOT','4.5'));MBAR=float(os.environ.get('MBAR','4.0'))
_Z4=np.load('/home/claude/mech/sdf4.npz');SD4={k:_Z4[k] for k in _Z4.files}
def sd4(g,i,P): return _lookup(SD4[g],i,np.atleast_2d(P))
# cover group of the plate that carries a feature: child plate / holder plate per coupling
CHILDC={'head':'BACKLEVER','armL':'BACKLEVER','armR':'NAKL','fistL':'FISTL','fistR':'FISTR','legL':'LEGS','legR':'LEGS','braidL':'BRAIDS','braidR':'BRAIDS'}
HOLDC={'car':'ALL','bar':'ALL','rock':'ALL','head':'HEAD','torso':'TORSO','world':'ALL'}
def conceal(out,ex,p):
    r=[];ORIENT.clear()
    idx=np.linspace(0,N-1,5).astype(int)
    for c,k in PREF.items():
        h=HOLD[c];cc=CHILDC[c];hc=HOLDC[h];Qb=[p[k+'Qx'],p[k+'Qy']];Gb=[p[k+'Gx'],p[k+'Gy']]
        Qw=np.array([to_world(out[c][i],Qb) for i in range(N)])
        hp=[frame_pose(h,out,ex,i) for i in range(N)];Gw=np.array([to_world(hp[i],Gb) for i in range(N)])
        # A: pin Q on the child plate, slot (path of Q) in the holder plate
        pA=[np.maximum(0,np.array([sd4(cc,i,Qw[i])[0] for i in range(0,N,2)])+MPIN)]
        Ql=np.array([rot(-np.radians(hp[i][2]))@(Qw[i]-hp[i][:2]) for i in range(N)]);samp=Ql[np.argsort(Ql[:,0]+Ql[:,1]*1e-3)][idx]
        for i in range(0,N,3): pA.append(np.maximum(0,sd4(hc,i,np.array([to_world(hp[i],s_) for s_ in samp]))+MSLOT))
        pA=np.concatenate(pA)
        # B: pin G on the holder plate, slot (path of G) in the child plate
        pB=[np.maximum(0,np.array([sd4(hc,i,Gw[i])[0] for i in range(0,N,2)])+MPIN)]
        Gl=np.array([rot(-np.radians(out[c][i][2]))@(Gw[i]-out[c][i][:2]) for i in range(N)]);sampB=Gl[np.argsort(Gl[:,0]+Gl[:,1]*1e-3)][idx]
        for i in range(0,N,3): pB.append(np.maximum(0,sd4(cc,i,np.array([to_world(out[c][i],s_) for s_ in sampB]))+MSLOT))
        pB=np.concatenate(pB)
        fo=FORCE.get(c)
        if fo=='B' or (fo is None and (pB**2).sum()<(pA**2).sum()): r.append(pB);ORIENT[c]='B'
        else: r.append(pA);ORIENT[c]='A'
    R0=ex['R0']
    for i in range(0,N,3):
        ps=[]
        for c in ('braidL','braidR'):
            k=PREF[c];Gm=to_world(frame_pose('rock',out,ex,i),[p[k+'Gx'],p[k+'Gy']])
            Qw=to_world(out[c][i],[p[k+'Qx'],p[k+'Qy']]) if ORIENT.get(c,'A')=='A' else Gm;ps+=[R0+(Qw-R0)*s for s in (0.33,0.66)]
        ps+=[R0+(ex['K3'][i]-R0)*s for s in (0.33,0.66)]
        r.append(np.maximum(0,sd4('ALL',i,np.array(ps))+MBAR))
        P=ex['P'][i];W=ex['W'][i];r.append(np.maximum(0,sd4('TORSO',i,np.array([P+(W-P)*s for s in (0.25,0.5,0.75)]))+MBAR))
    return CW[0]*np.concatenate([np.ravel(z) for z in r]) if CW[0] else np.zeros(1)
_errors_core=errors
def errors(out,ex,q):
    e,rep=_errors_core(out,ex,q);c=conceal(out,ex,mirror_pairs(dict(zip(KEYS,q))));rep['conceal']=(np.abs(c).sum(),np.abs(c).max());return np.r_[e,c],rep
