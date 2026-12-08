# v3 geometry: parts, features, per-frame poses
import sys,json;sys.path.insert(0,'/home/claude/mech')
from v3sim import *
import artsil
from shapely.geometry import Polygon,Point,LineString,MultiPolygon
from shapely.ops import unary_union
from shapely import affinity
HOLE=1.6;BOSS=4.0;BARW=6.5;SLOTW=3.4;SLOTWALL=2.4
Q=json.load(open('/home/claude/mech/v3q.json'))
q=np.array([Q.get(k,P0[k]) for k in KEYS]);OUT,EX=simulate(q);p=dict(zip(KEYS,q))
GLc=GPOS['GL'].copy();GRc=GPOS['GR'].copy();GPc=GRc+22.5*np.array([np.cos(np.radians(-20)),np.sin(np.radians(-20))])   # 2x pinion below-right of GR
def rotm(a): c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
POSE={}
for b in OUT: POSE[b]=OUT[b].copy()
POSE['car']=np.c_[EX['P'],np.zeros(N)];POSE['vs']=np.c_[np.zeros(N),EX['P'][:,1],np.zeros(N)];POSE['hs2']=np.c_[EX['W'],np.zeros(N)]
Wr=np.array([p['rWx'],p['rWy']]);POSE['rock']=np.c_[np.tile(Wr,(N,1)),np.degrees(EX['psi'])]
POSE['GL']=np.c_[np.tile(GLc,(N,1)),np.degrees(t)];POSE['GR']=np.c_[np.tile(GRc,(N,1)),-np.degrees(t)];POSE['GP']=np.c_[np.tile(GPc,(N,1)),np.degrees(2*t)]
POSE['wall']=np.zeros((N,3))
def wpt_(b,pt): P=POSE[b];pt=np.asarray(pt,float);return np.array([P[i,:2]+rotm(np.radians(P[i,2]))@pt for i in range(N)])
def lpt_(b,Pw): P=POSE[b];return np.array([rotm(-np.radians(P[i,2]))@(Pw[i]-P[i,:2]) for i in range(N)])
TR_=track(OUT,EX,p)
# crank pins (world)
def crankw(g,e,ph,k=1):
    O={'GL':GLc,'GR':GRc,'GP':GPc}[g];dr={'GL':1,'GR':-1,'GP':1}[g]
    return np.array([O+e*np.array([np.cos(k*t[i]+ph),dr*np.sin(k*t[i]+ph)]) for i in range(N)])
CP={'car':crankw('GL',p['A1'],p['f1']),'hs2':crankw('GR',p['A3'],p['f3']),'vs':crankw('GP',p['A2'],p['f2']+np.pi/2,2),
    'rodAL':crankw('GR',p['aLe'],p['aLph']),'rodAR':crankw('GL',p['aRe'],p['aRph']),'rodK':crankw('GR',p['kE'],p['kPh'])}
# links/rods poses: origin at first end, x-axis toward second end
def seg_pose(A,B): d=B-A;return np.c_[A,np.degrees(np.arctan2(d[:,1],d[:,0]))]
LINKS={'lnkH':('hG','hQ'),'lnkFR':('fRQ','fRG'),'lnkFL':('fLQ','fLG'),'lnkLL':('lLQ','lLG'),'lnkLR':('lRQ','lRG'),'lnkBL':('bLG','bLQ'),'lnkBR':('bRG','bRQ')}
for k,(a,b) in LINKS.items(): POSE[k]=seg_pose(TR_[a],TR_[b])
RODS={'rodAL':'aLQ','rodAR':'aRQ','rodK':'kU'}
for k,b in RODS.items(): POSE[k]=seg_pose(CP[k],TR_[b])
# eccentric discs ride on gear shafts: pose = gear center & gear angle; disc center offset in gear frame
ECC={'eccAL':('GR','rodAL'),'eccAR':('GL','rodAR'),'eccK':('GR','rodK')}
for k,(g,r) in ECC.items(): POSE[k]=POSE[g].copy()
CRK={'crkCar':('GL','car'),'crkHS2':('GR','hs2'),'crkVS':('GP','vs')}
for k,(g,r) in CRK.items(): POSE[k]=POSE[g].copy()
# art silhouettes in body frames (art driver frames are author frames; head art driver headN, legs legLg -> map with mean offsets)
def art(name,body,off=(0,0)):
    g=artsil.SIL[name][1];return affinity.translate(g,*off)
ART={'torso':[art('p_платье_wb','torso')],'head':[art('g_голова','head',(-6.7,-30.54))],'armLf':[art('линза','armL')],'armRb':[art('накладка','armR')],
     'collar':[art('g_воротник','armR')],'fistL':[art('g_рука_Л','fistL')],'fistR':[art('g_рука_П','fistR')],'legL':[art('лист_нога_Л','legL',(1.56,0.2))],
     'legR':[art('лист_нога_П','legR')],'braidL':[art('лист_коса_Л','braidL')],'braidR':[art('лист_коса_П','braidR')]}
for b in ('armLf','armLb'): POSE[b]=POSE['armL']
for b in ('armRb','collar'): POSE[b]=POSE['armR']
POSE['headL']=POSE['head']
