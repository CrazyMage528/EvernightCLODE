import sys,json,time;sys.path.insert(0,'/home/claude/mech')
from v3parts import *
from shapely import STRtree
FR=list(range(0,N,2))
names=list(PARTS);idx={k:i for i,k in enumerate(names)}
t0=time.time()
SOLID={};OUTER={}
for k,pt in PARTS.items():
    P,C=pt.poly();SOLID[k]=P.difference(C);OUTER[k]=P
WP={k:[PARTS[k].world(i,SOLID[k]) for i in FR] for k in names}
GEARS=unary_union([Point(*GLc).buffer(16.2),Point(*GRc).buffer(16.2),Point(*GPc).buffer(8.6)])
WP['gears']=[GEARS for i in FR];names.append('gears')
print('polys',time.time()-t0,flush=True)
CLR=0.6
# --- same-layer conflicts
conf=set()
for fi in range(len(FR)):
    geoms=[WP[k][fi].buffer(CLR/2,8) for k in names];tree=STRtree(geoms)
    for i,g in enumerate(geoms):
        for j in tree.query(g,predicate='intersects'):
            if j>i: conf.add((names[i],names[j]))
print('conflicts',len(conf),time.time()-t0,flush=True)
# --- pins
def wtraj(b,pt): return wpt_(PARTS[b].pose,pt)
def hp(b,nm): return [h for h in PARTS[b].holes if h[0]==nm][0][1]
PINS=[]   # (a,b,traj(N,2),r)
def pin(a,b,traj,r=1.8): PINS.append((a,b,np.asarray(traj),r))
pin('car','torso',EX['P']);pin('hs2','torso',EX['W'])
nk=wtraj('torso',PIN['head_t']);pin('headL','torso',nk,2.5);pin('torso','head',nk,2.5)
s=wtraj('torso',PIN['armL_t']);pin('armLb','torso',s,2.5)
for lp in LENSP: pin('armLb','armLf',wtraj('armLb',lp),1.6)
s=wtraj('torso',PIN['armR_t']);pin('armRb','torso',s,2.5);pin('torso','collar',s,2.5)
pin('armLb','fistL',wtraj('armLb',PIN['elL_a']));pin('armRb','fistR',wtraj('armRb',PIN['elR_a']))
for a,b,nm in (('fistL','lnkFL','fLQ'),('lnkFL','headL','fLG'),('fistR','lnkFR','fRQ'),('lnkFR','headL','fRG'),('car','lnkH','hG'),('lnkH','headL','hQ'),
               ('rodAL','armLb','aLQ'),('rodAR','armRb','aRQ'),('rodK','rock','kU'),('legL','lnkLL','lLQ'),('lnkLL','torso','lLG'),('legR','lnkLR','lRQ'),('lnkLR','torso','lRG'),
               ('rock','lnkBL','bLG'),('lnkBL','braidL','bLQ'),('rock','lnkBR','bRG'),('lnkBR','braidR','bRQ')):
    pin(a,b,TR_[nm])
pin('headL','braidL',wtraj('headL',PIN['brL_h']));pin('headL','braidR',wtraj('headL',PIN['brR_h']))
pin('crkCar','car',CP['car'],1.6);pin('crkHS2','hs2',CP['hs2'],1.6);pin('crkVS','vs',CP['vs'],1.6)
for j in (0,1): pin('vs','car',cg_w[j],1.6)
st=lambda P_:np.repeat(np.asarray(P_,float)[None],N,0)
from cover import PANEL
def mount(part,w,r=1.6):
    pin('wall' if PANEL.buffer(-3).contains(Point(*w)) else 'rear',part,st(w),r)
for w in VSwall: mount('vs',w)
for w in HSwall: mount('hs2',w)
mount('rock',Wr,2.0);pin('wall','legL',st(PIN['legL_w']),2.0);pin('wall','legR',st(PIN['legR_w']),2.0)
SHAFT=[('GL',['eccAR','crkCar']),('GR',['eccAL','eccK','crkHS2']),('GP',['crkVS'])]
GC={'GL':GLc,'GR':GRc,'GP':GPc}
for g,parts in SHAFT:
    for pt in parts: pin('gears',pt,st(GC[g]),2.0)
# blockers per pin: parts (other than a,b) whose solid overlaps pin disc at some frame
blk=[]
for a,b,tr,r in PINS:
    B=set()
    for fi,i in enumerate(FR):
        d=Point(*tr[i]).buffer(r+0.4,12)
        for k in names:
            if k in (a,b) or k in ('wall','rear'): continue
            if a=='gears' and any(b in ps and k in ps for g_,ps in SHAFT): continue
            if WP[k][fi].intersects(d): B.add(k)
    blk.append(B)
print('pins',len(PINS),time.time()-t0,flush=True)
# pins crossing the front panel plane (back part -> front part) must clear the panel
FRONTP={'legL','legR','lnkLL','lnkLR','torso','armLf','head','fistL','fistR','collar'}
panel_hits=[]
for a,b,tr,r in PINS:
    if (a in FRONTP)!=(b in FRONTP) and 'wall' not in (a,b):
        d=min(PANEL.distance(Point(*tr[i])) for i in range(N))
        if d<r+0.5: panel_hits.append((a,b,round(d,2)))
print('pins through panel:',panel_hits)
# --- cuttability: can blocker c get a clearance slot along the pin's relative path?
import pickle
NOCUT={'torso','head','armLf','collar','fistL','fistR'}
try: VIS2=pickle.load(open('/home/claude/mech/visible_art.pkl','rb'))
except Exception: VIS2={}
def protect(c):
    pt=PARTS[c];g=[Point(*h[1]).buffer(h[2]+1.2) for h in pt.holes]+[LineString([a_,b_]).buffer(SLOTW/2+SLOTWALL) if np.linalg.norm(b_-a_)>1e-6 else Point(*a_).buffer(SLOTW/2+SLOTWALL) for nm,a_,b_ in pt.slots]
    return unary_union(g)
CUT={}
for pi_,((a,b,tr,r),B) in enumerate(zip(PINS,blk)):
    for c in B:
        if c in NOCUT or c=='gears': continue
        rel=lpt_(PARTS[c].pose,tr);cut=LineString(rel).buffer(r+0.8,12) if len(rel)>1 else Point(*rel[0]).buffer(r+0.8)
        if cut.intersects(protect(c)): continue
        vis=VIS2.get({'armRb':'armRb'}.get(c,c))
        if vis is not None and cut.intersects(vis): continue
        rest=SOLID[c].difference(cut);pieces=[g_ for g_ in getattr(rest,'geoms',[rest]) if g_.area>3]
        if len(pieces)!=1: continue
        CUT[(pi_,c)]=cut
print('cuttable',len(CUT),'of',sum(len(B) for B in blk))
pickle.dump(CUT,open('v3cuts.pkl','wb'))
json.dump({'conf':sorted(conf),'pins':[(a,b,sorted(B),[c for c in B if (pi_,c) in CUT]) for pi_,((a,b,tr,r),B) in enumerate(zip(PINS,blk))]},open('v3layer_data.json','w'),ensure_ascii=False)
