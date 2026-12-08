# v5 construction: every printed plate with its holes, pins, arc grooves; body poses per frame.
# Run with the motion env (v5q_motion_ok.env).  Collar is glued to the head (COLLAR on head).
import sys,os,json;sys.path.insert(0,'/home/claude/mech')
os.environ.setdefault('SDF4','/home/claude/mech/sdf4H.npz')
import numpy as np,v5sim as M
from artsil import SIL
from cover import BOX,PANEL
from shapely.geometry import Polygon,Point,LineString,MultiPolygon,box as sbox
from shapely.ops import unary_union
from shapely import affinity
from scipy.sparse.csgraph import minimum_spanning_tree
N=M.N;rot=M.rot;t=M.t
q=np.array([M.P0[k] for k in M.KEYS]);OUT,EX=M.simulate(q);p=M.mirror(dict(zip(M.KEYS,q)));PIN=M.PIN
# ---------------- hardware ----------------
PIN_R=1.0          # steel pins / M2 screws, d=2
HOLE=1.1           # clearance hole radius for a pin
BOSS=3.5           # material around a hole
SLOTW=2.3          # groove width (pin d=2 + 0.3)
WALL=2.4           # material around a groove
BARW=6.0           # connecting web width
AX_R=1.5           # keyed axles d=3 (D-shaft) for bodies whose plates sit in several layers
# ---------------- poses ----------------
def comp(o,off): return np.array([[*(o[i,:2]+rot(np.radians(o[i,2]))@np.array(off)),o[i,2]] for i in range(N)])
POSE={k:v.copy() for k,v in OUT.items()}
O=np.array([p['gx'],p['gy']])
POSE['world']=np.zeros((N,3))
POSE['gear']=np.c_[np.tile(O,(N,1)),np.degrees(t)]
POSE['bar']=np.c_[EX['P'][:,0],np.zeros(N),np.zeros(N)]
POSE['car']=np.c_[EX['P'],np.zeros(N)]
POSE['rod']=np.c_[EX['K3'],np.degrees(EX['psi'])]
def W(b,pt):  P_=POSE[b];pt=np.asarray(pt,float);return np.array([P_[i,:2]+rot(np.radians(P_[i,2]))@pt for i in range(N)])
def Lc(b,Pw): P_=POSE[b];return np.array([rot(-np.radians(P_[i,2]))@(Pw[i]-P_[i,:2]) for i in range(N)])
def wgeom(g,pose): return affinity.translate(affinity.rotate(g,pose[2],origin=(0,0)),pose[0],pose[1])
# art silhouettes in body frames
_rH=np.array([-0.24994609,-18.26559893,-9.7528542])        # collar in headN frame (mean author relative pose)
HEADN=(-6.7,-30.54)
def _tf(g,off=(0,0),ang=0.0): return affinity.translate(affinity.rotate(g,ang,origin=(0,0)),*off)
_collar_in_head=_tf(_tf(SIL['g_воротник'][1],tuple(_rH[:2]),0),(0,0))
_collar_in_head=affinity.translate(affinity.rotate(SIL['g_воротник'][1],_rH[2],origin=(0,0)),*_rH[:2])   # collar in headN frame
ART={'torso':SIL['p_платье_wb'][1],'head':_tf(SIL['g_голова'][1],HEADN),'collar':_tf(_collar_in_head,HEADN),
     'lens':SIL['линза'][1],'nakl':SIL['накладка'][1],'fistL':SIL['g_рука_Л'][1],'fistR':SIL['g_рука_П'][1],
     'legL':_tf(SIL['лист_нога_Л'][1],M.LEGOFF),'legR':SIL['лист_нога_П'][1],'braidL':SIL['лист_коса_Л'][1],'braidR':SIL['лист_коса_П'][1]}
# ---------------- part model ----------------
class Part:
    def __init__(s,name,body,kind):
        s.name=name;s.body=body;s.kind=kind;s.holes=[];s.pins=[];s.grooves=[];s.art=None;s.extra=[];s.cut=[];s.web=True;s.webs=[]
    def hole(s,nm,pt,r=HOLE,boss=BOSS): s.holes.append((nm,np.asarray(pt,float),r,boss));return s
    def pin(s,nm,pt,boss=BOSS): s.pins.append((nm,np.asarray(pt,float),boss));return s      # pin pressed into this plate
    def groove(s,nm,path,w=SLOTW): s.grooves.append((nm,np.asarray(path,float),w));return s
    def anchors(s):
        a=[h[1] for h in s.holes]+[q_[1] for q_ in s.pins]+[g_[1][len(g_[1])//2] for g_ in s.grooves]
        if s.art is not None: a.append(np.array(s.art.representative_point().coords[0]))
        return a
    def solid(s):
        g=[Point(*h[1]).buffer(h[3],32) for h in s.holes]+[Point(*q_[1]).buffer(q_[2],32) for q_ in s.pins]
        g+=[LineString(gr[1]).buffer(gr[2]/2+WALL,16) if np.ptp(gr[1],0).max()>1e-3 else Point(*gr[1][0]).buffer(gr[2]/2+WALL) for gr in s.grooves]
        if s.art is not None: g.append(s.art)
        g+=s.extra+s.webs
        if s.web:
            A=s.anchors()
            if len(A)>1:
                Pm=np.array(A);Dm=np.linalg.norm(Pm[:,None]-Pm[None],axis=2);mst=minimum_spanning_tree(Dm).toarray()
                for i,j in zip(*np.nonzero(mst)): g.append(LineString([Pm[i],Pm[j]]).buffer(BARW/2,16))
        P_=unary_union(g)
        cuts=[Point(*h[1]).buffer(h[2],32) for h in s.holes]+[LineString(gr[1]).buffer(gr[2]/2,16) if np.ptp(gr[1],0).max()>1e-3 else Point(*gr[1][0]).buffer(gr[2]/2) for gr in s.grooves]+s.cut
        return P_.difference(unary_union(cuts)) if cuts else P_
    def world(s,i): return wgeom(s.shape,POSE[s.body][i])
PARTS={}
def add(pt): PARTS[pt.name]=pt;return pt
def P2(k): return np.array([p[k+'x'],p[k+'y']])
def path_in(holder,child,pt_child): return Lc(holder,W(child,pt_child))     # path of a child point in the holder frame
# ---------------- JOINTS (for layering): (kind, part_a, part_b, body_for_path, point_in_body) ----------------
JOINTS=[]
def joint(kind,a,b,body,pt,extra=None): JOINTS.append(dict(kind=kind,a=a,b=b,body=body,pt=np.asarray(pt,float),**(extra or {})))
# ================= parts =================
# pins on the gear (gear frame)
KP={'K1':p['A1']*np.array([np.cos(p['f1']),np.sin(p['f1'])]),'K2':p['A3']*np.array([np.cos(p['f3']),np.sin(p['f3'])]),'K3':p['e3']*np.array([np.cos(p['f4']),np.sin(p['f4'])])}
assert np.allclose(W('gear',KP['K3']),EX['K3'],atol=1e-6) and np.allclose(W('gear',KP['K2']),EX['W'],atol=1e-6)
RGEAR=20.0
# cam: flat follower on the carriage; support function of the cam in world +y direction = r0 + dPy(t)
R0=15.0
def cam_profile(n=720):
    psi=np.linspace(0,2*np.pi,n,endpoint=False);tt=np.pi/2-psi
    h=R0+p['A2']*np.cos(2*tt+p['f2'])+p['A2b']*np.cos(tt+p['f2b'])
    dh=(2*p['A2']*np.sin(2*tt+p['f2'])+p['A2b']*np.sin(tt+p['f2b']))     # dh/dpsi = -dh/dt
    return np.c_[h*np.cos(psi)-dh*np.sin(psi),h*np.sin(psi)+dh*np.cos(psi)]
CAM=Polygon(cam_profile()).buffer(0)
YF=O[1]+R0-p['y0']                    # follower face height in the car frame
camc=np.array([[*(wgeom(CAM,POSE['gear'][i]).bounds)] for i in range(N)])
assert np.allclose(camc[:,3]-O[1]-R0,EX['P'][:,1]-p['y0'],atol=0.05), 'cam support mismatch'
# contact x (world) per frame -> follower width in car frame
def contact_x(i):
    g=wgeom(CAM,POSE['gear'][i]);c=np.array(g.exterior.coords);top=c[c[:,1]>c[:,1].max()-0.02];return top[:,0].mean()
CX=np.array([contact_x(i) for i in range(N)])-EX['P'][:,0]
add(Part('gear','gear','gear')).hole('ax',[0,0],r=AX_R,boss=4).pin('K1',KP['K1']).pin('K2',KP['K2']).pin('K3',KP['K3']);PARTS['gear'].extra=[Point(0,0).buffer(RGEAR,96)];PARTS['gear'].web=False
add(Part('cam','gear','gear')).hole('ax',[0,0],r=AX_R,boss=4);PARTS['cam'].extra=[CAM];PARTS['cam'].web=False
# bar (scotch yoke + mast): yoke groove for K1, horizontal guide grooves on 2 fixed pins, car guide pins, arm grooves, rod guide pin
yoke=path_in('bar','gear',KP['K1'])
GUIDE_BAR=[np.array([-22.0,-38.5]),np.array([22.0,-38.5])]          # fixed pins (rear wall), world
add(Part('bar','bar','mech')).groove('K1',yoke).groove('gb1',Lc('bar',np.repeat(GUIDE_BAR[0][None],N,0))).groove('gb2',Lc('bar',np.repeat(GUIDE_BAR[1][None],N,0)))
PARTS['bar'].groove('aLQ',path_in('bar','armL',P2('aLQ'))).groove('aRQ',path_in('bar','armR',P2('aRQ'))).pin('Gd',[p['gdx'],p['gdy']])
# car: pivot pin P, head groove, flat follower foot, 2 vertical grooves riding on bar pins
CARPIN_BAR=[np.array([p['x0']-4.0,-2.0]),np.array([p['x0']-4.0,24.0])]   # pins on the bar (bar frame), car slides vertically on them
add(Part('car','car','mech')).pin('P',[0,0]).groove('hQ',path_in('car','head',P2('hQ')))
for j,cp_ in enumerate(CARPIN_BAR):
    PARTS['bar'].pin('cp%d'%j,cp_);PARTS['car'].groove('cp%d'%j,Lc('car',W('bar',cp_)))
PARTS['car'].extra=[sbox(CX.min()-3,YF,CX.max()+3,YF+3.0)]      # follower foot (flat face at YF)
# rod: ring on K3, straight slot on the mast pin Gd, braid grooves
add(Part('rod','rod','mech')).hole('K3',[0,0]).groove('Gd',path_in('rod','bar',[p['gdx'],p['gdy']])).groove('bLQ',path_in('rod','braidL',P2('bLQ'))).groove('bRQ',path_in('rod','braidR',P2('bRQ')))
# torso: front art plate + back plate (spine) on one keyed axle at P
Pb=np.array([p['Pbx'],p['Pby']])
POSTS=json.load(open('/home/claude/mech/v5posts.json'))
add(Part('torso','torso','art')).pin('head',PIN['head_t'],boss=0).pin('shL',PIN['armL_t'],boss=0).pin('shR',PIN['armR_t'],boss=0);PARTS['torso'].art=ART['torso'];PARTS['torso'].web=False
for j,pp in enumerate(POSTS['torso']): PARTS['torso'].hole('post%d'%j,pp,r=PIN_R,boss=0)
add(Part('torsoB','torso','mech')).hole('P',Pb).groove('K2',path_in('torso','gear',KP['K2'])).groove('lLQ',path_in('torso','legL',P2('lLQ'))).groove('lRQ',path_in('torso','legR',P2('lRQ')))
for j,pp in enumerate(POSTS['torso']): PARTS['torsoB'].hole('post%d'%j,pp)
# head: art plate (+collar glued in front) + back lever on a keyed axle at the neck pivot
FG=(P2('fLG')+P2('fRG'))/2          # one shared pin drives both fist back-levers
add(Part('head','head','art')).hole('piv',PIN['head_h'],boss=0);PARTS['head'].art=ART['head'];PARTS['head'].web=False;PARTS['head'].extra=[ART['collar'].buffer(-0.6)]
for j,pp in enumerate(POSTS['head']): PARTS['head'].hole('post%d'%j,pp,boss=0)
for j,pp in enumerate(POSTS['collar']): PARTS['head'].hole('cpost%d'%j,pp,boss=0)
add(Part('collar','head','art'));PARTS['collar'].art=ART['collar'];PARTS['collar'].web=False
for j,pp in enumerate(POSTS['collar']): PARTS['collar'].hole('cpost%d'%j,pp,boss=0)
add(Part('headB','head','mech')).hole('post0',POSTS['head'][0]).hole('post1',POSTS['head'][1]).pin('hQ',P2('hQ')).pin('fG',FG).pin('brL',PIN['brL_h']).pin('brR',PIN['brR_h'])
# arms
add(Part('lens','armL','art')).hole('post0',POSTS['lens'][0],boss=0).hole('el',PIN['elL_a'],r=PIN_R);PARTS['lens'].art=ART['lens']
add(Part('armLB','armL','mech')).hole('sh',PIN['armL_a']).pin('aLQ',P2('aLQ')).hole('post0',POSTS['lens'][0])
add(Part('nakl','armR','art')).hole('sh',PIN['armR_a']).pin('aRQ',P2('aRQ')).hole('el',PIN['elR_a'],r=PIN_R);PARTS['nakl'].art=ART['nakl']
# fists: art plate keyed on the elbow axle + small back lever with the groove for the head pin
for s_,el in (('L','elL_f'),('R','elR_f')):
    add(Part('fist'+s_,'fist'+s_,'art')).hole('ax',PIN[el],r=PIN_R,boss=0);PARTS['fist'+s_].art=ART['fist'+s_];PARTS['fist'+s_].web=False
    add(Part('fist'+s_+'B','fist'+s_,'mech')).hole('ax',PIN[el],r=PIN_R).groove('fG',path_in('fist'+s_,'head',FG))
# legs, braids
for s_,k in (('L','lL'),('R','lR')):
    add(Part('leg'+s_,'leg'+s_,'art')).hole('piv',[0,0]).pin(k+'Q',P2(k+'Q'));PARTS['leg'+s_].art=ART['leg'+s_]
for s_,k,pv in (('L','bL','brL_b'),('R','bR','brR_b')):
    add(Part('braid'+s_,'braid'+s_,'art')).hole('piv',PIN[pv]).pin(k+'Q',P2(k+'Q'));PARTS['braid'+s_].art=ART['braid'+s_]
# fixed: box front (front-most), visible back panel (leg pivot pins), rear wall (gear axle, bar guide pins)
add(Part('boxfront','world','fixed'));PARTS['boxfront'].extra=[sbox(*BOX)];PARTS['boxfront'].web=False
add(Part('panel','world','fixed')).pin('legL',PIN['legL_w']).pin('legR',PIN['legR_w']);PARTS['panel'].extra=[PANEL];PARTS['panel'].web=False
add(Part('rear','world','fixed')).hole('gear',O,r=AX_R).pin('gb1',GUIDE_BAR[0]).pin('gb2',GUIDE_BAR[1]);PARTS['rear'].extra=[sbox(*BOX).union(PANEL)];PARTS['rear'].web=False
import pickle as _pk
ROUTES=_pk.load(open('/home/claude/mech/v5routes.pkl','rb')) if os.path.exists('/home/claude/mech/v5routes.pkl') and os.environ.get('NOROUTE','0')!='1' else {}
for k,v in PARTS.items():
    if k in ROUTES:
        v.web=False;v.webs=[LineString(l_).buffer(BARW/2,16) for l_ in ROUTES[k]['lines']]
        if ROUTES[k].get('clip') is not None: v.clip=ROUTES[k]['clip']
for k,v in PARTS.items():
    v.shape=v.solid()
    if getattr(v,'clip',None) is not None:
        keep=unary_union([Point(*h[1]).buffer(h[2]+1.2,24) for h in v.holes]+[Point(*q_[1]).buffer(PIN_R+1.2,24) for q_ in v.pins]+[LineString(g_[1]).buffer(g_[2]/2+1.2,16) for g_ in v.grooves])
        v.shape=v.shape.intersection(v.clip.union(keep)).buffer(0)

# ---------------- joints ----------------
# pin: pin pressed in part a, engages hole/groove in part b.  axle: keyed plates + bearing plates on one axis.
def jpin(a,b,body,pt,r=PIN_R): JOINTS.append(dict(kind='pin',members=[a,b],ends=[a,b],body=body,pt=np.asarray(pt,float),r=r))
def jaxle(plates,bearings,body,pt): JOINTS.append(dict(kind='axle',members=plates+bearings,ends=plates+bearings,body=body,pt=np.asarray(pt,float),r=AX_R))
for k in ('K1','K2','K3'): jpin('gear',{'K1':'bar','K2':'torsoB','K3':'rod'}[k],'gear',KP[k])
jpin('bar','rod','bar',[p['gdx'],p['gdy']])
for j,cp_ in enumerate(CARPIN_BAR): jpin('bar','car','bar',cp_)
for g_ in GUIDE_BAR: jpin('rear','bar','world',g_)
jpin('headB','car','head',P2('hQ'));jpin('headB','fistLB','head',FG);jpin('headB','fistRB','head',FG)
jpin('headB','braidL','head',PIN['brL_h']);jpin('headB','braidR','head',PIN['brR_h'])
jpin('armLB','bar','armL',P2('aLQ'));jpin('nakl','bar','armR',P2('aRQ'));jpin('torso','nakl','armR',PIN['armR_a'])
jpin('panel','legL','world',PIN['legL_w']);jpin('panel','legR','world',PIN['legR_w'])
jpin('legL','torsoB','legL',P2('lLQ'));jpin('legR','torsoB','legR',P2('lRQ'))
jpin('braidL','rod','braidL',P2('bLQ'));jpin('braidR','rod','braidR',P2('bRQ'))
jpin('car','torsoB','torso',Pb)
def jpost(a,b,body,pt): JOINTS.append(dict(kind='post',members=[a,b],ends=[a,b],body=body,pt=np.asarray(pt,float),r=PIN_R))
for pp in POSTS['torso']: jpost('torso','torsoB','torso',pp)
jpin('torso','head','head',PIN['head_h'])
for pp in POSTS['head']: jpost('head','headB','head',pp)
for pp in POSTS['collar']: jpost('collar','head','head',pp)
jpin('torso','armLB','armL',PIN['armL_a'])
for pp in POSTS['lens']: jpost('lens','armLB','armL',pp)
jaxle(['fistL','fistLB'],['lens'],'fistL',PIN['elL_f']);JOINTS[-1]['r']=PIN_R
jaxle(['fistR','fistRB'],['nakl'],'fistR',PIN['elR_f']);JOINTS[-1]['r']=PIN_R
jaxle(['gear','cam'],['rear'],'gear',[0,0])
for J in JOINTS: J['path']=W(J['body'],J['pt'])
