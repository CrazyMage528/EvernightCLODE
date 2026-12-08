# export parts (body-frame polygons), layers, per-frame poses and pins for the Fusion build
import sys,json,pickle;sys.path.insert(0,'/home/claude/mech')
exec(open('/home/claude/mech/v3layers.py').read().split("# blockers per pin")[0])
Z=json.load(open('v3z.json'));CUT=pickle.load(open('v3cuts.pkl','rb'));used=json.load(open('v3cuts_used.json'))
Dd=json.load(open('v3layer_data.json'))
def polys(g):
    out=[]
    for gg in getattr(g,'geoms',[g]):
        if gg.area<1: continue
        gg=gg.simplify(0.12,preserve_topology=True)
        out.append({'ext':np.round(np.array(gg.exterior.coords)[:-1],3).tolist(),'holes':[np.round(np.array(h.coords)[:-1],3).tolist() for h in gg.interiors if Polygon(h).area>0.3]})
    return out
SHAPE={}
for k in names:
    g=SOLID[k]
    for pi_,c in used:
        if c==k: g=g.difference(CUT[(pi_,c)])
    pieces=[x for x in getattr(g,'geoms',[g]) if x.area>3];g=unary_union(pieces);SHAPE[k]=g
# gears (behind the wall): involute outlines
def gear_outline(z,m=1.0,n=12):
    rp=z*m/2;ra=rp+m;rf=rp-1.25*m;rb=rp*np.cos(np.radians(20))
    inv=lambda a:np.tan(a)-a
    pts=[]
    for i in range(z):
        th0=2*np.pi*i/z;half=np.pi/(2*z)+inv(np.arccos(rb/rp))
        rr=np.linspace(max(rb,rf),ra,n);al=np.array([inv(np.arccos(min(1,rb/r_))) for r_ in rr])
        left=[(r_*np.cos(th0-half+a_),r_*np.sin(th0-half+a_)) for r_,a_ in zip(rr,al)]
        right=[(r_*np.cos(th0+half-a_),r_*np.sin(th0+half-a_)) for r_,a_ in zip(rr,al)][::-1]
        pts+= [(rf*np.cos(th0-np.pi/z),rf*np.sin(th0-np.pi/z))]+left+right
    return Polygon(pts).buffer(0)
G30=gear_outline(30).difference(Point(0,0).buffer(1.5));G15=gear_outline(15).difference(Point(0,0).buffer(1.5))
SHAPE['GL']=G30;SHAPE['GR']=G30;SHAPE['GP']=G15
Z['GL']=-1;Z['GR']=-1;Z['GP']=-1
# wall: box region + always-covered region behind the figure, must contain the mount points
import cover
from cover import X0,Y1,RES
Fall=np.load('sdf.npz')['ALL'];always=(Fall.max(0)<-1.5).astype(np.uint8)
import cv2
cnts,_=cv2.findContours(always,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);big=max(cnts,key=cv2.contourArea)[:,0,:]
wallreg=Polygon(np.c_[X0+big[:,0]*RES,Y1-big[:,1]*RES]).buffer(0)
mounts=[PIN['legL_w'],PIN['legR_w'],Wr]+VSwall+HSwall+[GLc,GRc,GPc]
W=unary_union([wallreg.buffer(-0.5),Polygon([(-62,-75),(62,-75),(62,-10),(-62,-10)])]+[Point(*m_).buffer(5) for m_ in mounts])
for m_ in mounts: W=W.difference(Point(*m_).buffer(1.6))
SHAPE['wall']=W;Z['wall']=0
print('mounts inside always-covered region:',[bool(wallreg.buffer(-3).contains(Point(*m_))) for m_ in mounts])
POS={k:POSE[PARTS[k].pose].tolist() for k in names}
POS['wall']=np.zeros((N,3)).tolist();POS['GL']=POSE['GL'].tolist();POS['GR']=POSE['GR'].tolist();POS['GP']=POSE['GP'].tolist()
pins_out=[]
for (a,b,tr,r) in PINS:
    base=a  # pin rides with part a (in a's frame)
    if a=='wall': base='wall'
    rel=lpt_(PARTS[base].pose if base!='wall' else 'wall',tr) if base!='wall' else tr
    pins_out.append({'a':a,'b':b,'pt':np.round(rel[0],3).tolist(),'r':r,'za':Z.get(a,0),'zb':Z.get(b,0)})
out={'parts':{k:{'z':Z[k],'polys':polys(SHAPE[k])} for k in SHAPE},'pose':POS,'pins':pins_out,'N':N}
json.dump(out,open('v3_fusion.json','w'))
print('parts',len(out['parts']),'top z',max(Z.values()),'size',len(json.dumps(out))//1024,'KB')
