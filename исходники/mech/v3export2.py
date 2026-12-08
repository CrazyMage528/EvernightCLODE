# Export of the v3 mechanism for Fusion: panel architecture (Melonshu-style back panel + seat box)
# Layers: z -> Fusion Y in [-z*PITCH-T, -z*PITCH] (mm). x right, y up (Fusion Z), viewer at -Y.
import sys,json,pickle;sys.path.insert(0,'/home/claude/mech')
exec(open('/home/claude/mech/v3layers.py').read().split("# blockers per pin")[0])
from cover import PANEL
from shapely.geometry import box as sbox
from shapely import affinity
PITCH,T=3.0,2.5
Z=json.load(open('v3z.json'));CUT=pickle.load(open('v3cuts.pkl','rb'));used=json.load(open('v3cuts_used.json'))
ZB,ZF=min(Z.values()),max(Z.values())          # rear frame layer, top front layer
Z_FRONTWALL=ZF+1
FLOOR=-41.5                                      # base plate y -44..-42, 0.5 clearance
def polys(g):
    out=[]
    for gg in getattr(g,'geoms',[g]):
        if gg.area<1: continue
        gg=gg.simplify(0.1,preserve_topology=True)
        out.append({'ext':np.round(np.array(gg.exterior.coords)[:-1],3).tolist(),'holes':[np.round(np.array(h.coords)[:-1],3).tolist() for h in gg.interiors if Polygon(h).area>0.3]})
    return out
SHAPE={};KIND={}
for k in names:
    if k=='gears': continue
    g=SOLID[k]
    for pi_,c in used:
        if c==k: g=g.difference(CUT[(pi_,c)])
    pieces=[x for x in getattr(g,'geoms',[g]) if x.area>3];SHAPE[k]=unary_union(pieces)
    KIND[k]='front' if Z[k]>0 else 'back'
for k in ('lnkH','lnkFR','lnkFL','lnkLL','lnkLR','lnkBL','lnkBR','rodAL','rodAR','rodK'): KIND[k]='link'
for k in ('eccAL','eccAR','eccK','crkCar','crkHS2','crkVS'): KIND[k]='gear'
# ---------- gears: involute, m=1, 20 deg; phase found numerically so that meshing pairs never overlap
def gear_outline(z,m=1.0,n=10,bl=0.06):
    rp=z*m/2;ra=rp+m;rf=rp-1.25*m;rb=rp*np.cos(np.radians(20));inv=lambda a:np.tan(a)-a
    pts=[]
    for i in range(z):
        th0=2*np.pi*i/z;half=np.pi/(2*z)+inv(np.arccos(rb/rp))-bl/rp
        rr=np.linspace(max(rb,rf),ra,n);al=np.array([inv(np.arccos(min(1,rb/r_))) for r_ in rr])
        left=[(r_*np.cos(th0-half+a_),r_*np.sin(th0-half+a_)) for r_,a_ in zip(rr,al)]
        right=[(r_*np.cos(th0+half-a_),r_*np.sin(th0+half-a_)) for r_,a_ in zip(rr,al)][::-1]
        pts+=[(rf*np.cos(th0-np.pi/z),rf*np.sin(th0-np.pi/z))]+left+right
    return Polygon(pts).buffer(0)
G={'GL':gear_outline(30),'GR':gear_outline(30),'GP':gear_outline(15),'GM':gear_outline(20)}
GC={'GL':GLc,'GR':GRc,'GP':GPc}
# motor gear GM (20T) meshing GL from the lower left, inside the seat box; N20 body in front of the wall below the knees
GMANG=195.0;GMc=GLc+25.0*np.array([np.cos(np.radians(GMANG)),np.sin(np.radians(GMANG))]);GC['GM']=GMc
POSE['GM']=np.c_[np.tile(GMc,(N,1)),-POSE['GL'][:,2]*30/20]
def gw(k,i,body):
    return affinity.translate(affinity.rotate(body,POSE[k][i,2],origin=(0,0)),*GC[k])
def best_phase(fixed,fb,mov,z_mov):
    best=None
    for ph in np.arange(0,360/z_mov,0.125):
        b=affinity.rotate(G[mov],ph,origin=(0,0));ov=max(gw(fixed,i,fb).intersection(gw(mov,i,b)).area for i in range(0,N,2))
        if best is None or ov<best[0]: best=(ov,ph,b)
    return best
GB={'GL':G['GL']}
for mov,fix,zm in (('GR','GL',30),('GP','GR',15),('GM','GL',20)):
    ov,ph,b=best_phase(fix,GB[fix],mov,zm);GB[mov]=b;print('gear phase',mov,'vs',fix,'phase %.2f deg, max overlap %.4f mm2'%(ph,ov))
SHAFT_R=1.5
for k in GB:
    SHAPE[k]=GB[k].difference(Point(0,0).buffer(SHAFT_R if k!='GM' else 1.55));Z[k]=-1;KIND[k]='gear'
# hubs: gear + its rotor parts are fixed on a rotating 3 mm D-shaft
ROTOR={'GL':['eccAR','crkCar'],'GR':['eccAL','eccK','crkHS2'],'GP':['crkVS'],'GM':[]}
# ---------- wall = white panel + back wall of the seat box (z=0)
BOXR=sbox(-62,-44,62,-10)
WALL=unary_union([PANEL,BOXR])
WALLHOLES=[]
for a,b,tr,r in PINS:
    if a=='wall': WALLHOLES.append(tr[0])
for k in GC: WALLHOLES.append(GC[k])                    # shaft bearings (GM: motor shaft passes through)
W=WALL
for h in WALLHOLES[:-1]: W=W.difference(Point(*h).buffer(1.6))
W=W.difference(Point(*GMc).buffer(2.2))                  # N20 output shaft + clearance
SHAPE['wall']=W;Z['wall']=0;KIND['wall']='wall'
# ---------- rear frame z=ZB: box region + panel + corridor to rear mounts inside the always-covered region
from modelcover import ARTB
from cover import RES,X0,Y1
MM={k:v.astype(bool) for k,v in np.load('modelmasks.npz').items()}
alw=np.ones_like(MM['box'][0],bool)
for i in range(N):
    c=MM['box'][i].copy()
    for b_ in ARTB: c|=MM[b_][i]
    alw&=c
import cv2
cnts,_=cv2.findContours(alw.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
ALW=unary_union([Polygon(np.c_[X0+c_[:,0,0]*RES,Y1-c_[:,0,1]*RES]).buffer(0) for c_ in cnts if len(c_)>3]).buffer(-0.8)
rear_m=[tr[0] for a,b,tr,r in PINS if a=='rear']
R=unary_union([PANEL,BOXR])
for m_ in rear_m:
    cor=LineString([(m_[0],-6),m_]).buffer(6).union(Point(*m_).buffer(6))
    R=R.union(cor.intersection(ALW.buffer(0)))
    print('rear mount',np.round(m_,1),'covered:',ALW.contains(Point(*m_).buffer(4)))
for m_ in rear_m: R=R.difference(Point(*m_).buffer(1.6))
R=R.difference(Point(*GMc).buffer(6.5))                  # motor body passes nowhere near; keep for wiring
SHAPE['rear']=R;Z['rear']=ZB;KIND['rear']='wall'
# ---------- seat box front wall (z = top front layer + 1)
SHAPE['boxfront']=BOXR;Z['boxfront']=Z_FRONTWALL;KIND['boxfront']='wall'
static={'wall','rear','boxfront'}
# ---------- solid blocks (static frame), Fusion coordinates: x, y(world up), Y(depth)
def Yr(z0,z1):  # depth range covering layers z0..z1 (z0<=z1)
    return [-z1*PITCH-T,-z0*PITCH]
BLOCKS=[]
yb=Yr(ZB,Z_FRONTWALL)
BLOCKS.append({'name':'base','x':[-62,62],'y':[-44,-42],'Y':yb})
for s in (-1,1):
    BLOCKS.append({'name':'side%+d'%s,'x':sorted([s*60,s*62]),'y':[-42,-10],'Y':yb})
# N20 motor (12x10 body, 24 mm incl. gearbox) in the box corner, in front of the wall, shaft through it into the gear layer
BLOCKS.append({'name':'N20','x':[GMc[0]-6,GMc[0]+6],'y':[GMc[1]-5,GMc[1]+5],'Y':[-T-24.5,-T-0.5]})
# ---------- pins / shafts as cylinders, owned by the component that holds them
def holer(part,pt):
    best=None
    for h in getattr(PARTS.get(part),'holes',[]):
        d=np.linalg.norm(h[1]-pt)
        if d<0.3 and (best is None or h[2]<best): best=h[2]
    return best
PINO=[]
for a,b,tr,r in PINS:
    if a=='gears': continue
    za,zb=Z.get(a,0),Z.get(b,0)
    if a in ('wall','rear'): own='wall' if a=='wall' else 'rear';pt=tr[0]
    else: own=a;pt=lpt_(PARTS[a].pose,tr)[0]
    hr=holer(a,pt) if a not in ('wall','rear') else 1.6
    pr=min(hr or 1.6,1.6)-0.12
    z0,z1=min(za,zb),max(za,zb)
    PINO.append({'own':own,'a':a,'b':b,'pt':np.round(pt,3).tolist(),'r':round(pr,3),'Y':Yr(z0,z1)})
# merge coaxial pins (identical world trajectories): one physical axle through all layers
TRW=[]
for a,b,tr,r in PINS:
    if a=='gears': continue
    TRW.append(tr)
merged=[];used_=set()
for i in range(len(PINO)):
    if i in used_: continue
    grp=[i]
    for j in range(i+1,len(PINO)):
        if j not in used_ and np.abs(TRW[i]-TRW[j]).max()<0.05: grp.append(j);used_.add(j)
    p0=dict(PINO[i]);p0['Y']=[min(PINO[k]['Y'][0] for k in grp),max(PINO[k]['Y'][1] for k in grp)]
    p0['b']='+'.join(sorted(set(sum([[PINO[k]['a'],PINO[k]['b']] for k in grp],[]))-{p0['a']}))
    p0['r']=min(PINO[k]['r'] for k in grp);merged.append(p0)
print('pins merged',len(PINO),'->',len(merged),[m['a']+':'+m['b'] for m in merged if '+' in m['b']])
PINO=merged
for g,rot in ROTOR.items():
    zs=[Z[p_] for p_ in rot]+[-1]
    PINO.append({'own':g,'a':g,'b':'shaft','pt':[0,0],'r':1.45,'Y':[-2.8 if g!='GM' else -2.9,-min(zs)*PITCH]})   # from the wall front face to the back of the deepest rotor part
# ---------- checks
print('lowest moving point:',min(min(PARTS[k].world(i,SOLID[k]).bounds[1] for i in range(0,N,2)) for k in PARTS))
hits=[]
for a,b,tr,r in PINS:
    za,zb=Z.get(a,0),Z.get(b,0)
    if a in('wall','rear','gears') or b in ('wall',): continue
    if min(za,zb)<0<max(za,zb):
        d=[WALL.buffer(1.6).contains(Point(*p_)) for p_ in tr]
        if any(d): hits.append((a,b,int(np.sum(d))))
print('pins crossing the panel plane inside the wall:',hits)
mot=sbox(GMc[0]-6,GMc[1]-5,GMc[0]+6,GMc[1]+5)
fz=[k for k in PARTS if Z[k]>0 and any(PARTS[k].world(i,SOLID[k]).intersects(mot) for i in range(0,N,2))]
print('front parts over motor footprint:',fz)
gm=Point(*GMc).buffer(11.5)
bz=[k for k in PARTS if -2<=Z[k]<=-1 and any(PARTS[k].world(i,SOLID[k]).intersects(gm) for i in range(0,N,2))]
print('gear-layer neighbours over motor gear:',bz,' GM span x',round(GMc[0]-11,1),round(GMc[0]+11,1))
side=[k for k in PARTS if any(PARTS[k].world(i,SOLID[k]).intersects(unary_union([sbox(-62,-44,-59.5,-10),sbox(59.5,-44,62,-10)])) for i in range(0,N,2))]
print('parts touching box sides:',side)
# ---------- poses
POS={k:np.round(POSE[PARTS[k].pose],4).tolist() for k in PARTS}
for k in ('GL','GR','GP','GM'): POS[k]=np.round(POSE[k],4).tolist()
for k in static: POS[k]=np.zeros((N,3)).tolist()
out={'parts':{k:{'z':Z[k],'kind':KIND[k],'polys':polys(SHAPE[k])} for k in SHAPE},'pose':POS,'pins':PINO,'blocks':BLOCKS,'N':N,'PITCH':PITCH,'T':T}
json.dump(out,open('v3_fusion.json','w'))
print('parts',len(out['parts']),'pins',len(PINO),'blocks',len(BLOCKS),'z',ZB,'..',Z_FRONTWALL,'size',len(json.dumps(out))//1024,'KB')
