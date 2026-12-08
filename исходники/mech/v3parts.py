import sys,json;sys.path.insert(0,'/home/claude/mech')
import importlib
from v3geom import *
from scipy.sparse.csgraph import minimum_spanning_tree
class Part:
    def __init__(s,name,pose,zone):
        s.name=name;s.pose=pose;s.zone=zone;s.holes=[];s.slots=[];s.extra=[];s.cut=[];s.bars=[];s.mst=True;s.route=None;s.slotw={}
    def hole(s,nm,pt,r=HOLE,boss=BOSS): s.holes.append((nm,np.asarray(pt,float),r,boss));return s
    def slot(s,nm,traj_body,pin_r=1.5):
        c=traj_body.mean(0);u,sv,vt=np.linalg.svd(traj_body-c);d=vt[0];pr=(traj_body-c)@d;a=c+d*pr.min();b=c+d*pr.max()
        s.slots.append((nm,a,b));return s
    def poly(s,bars=True):
        g=[Point(*h[1]).buffer(h[3],24) for h in s.holes]
        for nm,a,b in s.slots: w_=s.slotw.get(nm,SLOTW);g.append(LineString([a,b]).buffer(w_/2+SLOTWALL,24) if np.linalg.norm(b-a)>1e-6 else Point(*a).buffer(w_/2+SLOTWALL))
        g+=s.extra
        if bars and s.route is not None:
            g.append(LineString(s.route).buffer(BARW/2,16))
        if bars and s.mst and s.route is None:
            pts=[h[1] for h in s.holes]+[(a+b)/2 for nm,a,b in s.slots]+([np.array(unary_union(s.extra).representative_point().coords[0])] if s.extra else [])
            if len(pts)>1:
                Pm=np.array(pts);Dm=np.linalg.norm(Pm[:,None]-Pm[None],axis=2);mst=minimum_spanning_tree(Dm).toarray()
                for i,j in zip(*np.nonzero(mst)):
                    if s.extra and unary_union(s.extra).buffer(-1).contains(LineString([Pm[i],Pm[j]])): continue
                    g.append(LineString([Pm[i],Pm[j]]).buffer(BARW/2,16))
        if bars: g+=s.bars
        P=unary_union(g)
        cuts=[Point(*h[1]).buffer(h[2],24) for h in s.holes]+[LineString([a,b]).buffer(s.slotw.get(nm,SLOTW)/2,16) if np.linalg.norm(b-a)>1e-6 else Point(*a).buffer(s.slotw.get(nm,SLOTW)/2) for nm,a,b in s.slots]+s.cut
        return P,unary_union(cuts)
    def world(s,i,P=None):
        if P is None: P,_=s.poly()
        x,y,a=POSE[s.pose][i];return affinity.translate(affinity.rotate(P,a,origin=(0,0)),x,y)
def L(b,Pw): return lpt_(b,Pw)
PARTS={}
def add(pt): PARTS[pt.name]=pt;return pt
# --- body pins in body frames
pP=np.array([p['Pbx'],p['Pby']])
add(Part('torso','torso','F')).hole('P',pP).slot('W',L('torso',EX['W'])).hole('neck',PIN['head_t'],boss=5.5).hole('shL',PIN['armL_t'],boss=5.5).hole('shR',PIN['armR_t'],boss=5.5).hole('lLG',[p['lLGx'],p['lLGy']]).hole('lRG',[p['lRGx'],p['lRGy']])
PARTS['torso'].extra=[ART['torso'][0].buffer(-1.0)]
add(Part('head','head','F')).hole('neck',PIN['head_h'],boss=5.5);PARTS['head'].extra=[ART['head'][0].buffer(-1.0)]
add(Part('headL','head','M')).hole('neck',PIN['head_h'],boss=5.5).hole('hQ',[p['hQx'],p['hQy']]).hole('fRG',[p['fRGx'],p['fRGy']]).hole('fLG',[p['fLGx'],p['fLGy']]).hole('brL',PIN['brL_h']).hole('brR',PIN['brR_h'])
LR=np.load('/home/claude/mech/lensreg.npy');_c=LR.mean(0);_u=np.linalg.svd(LR-_c)[2][0];_pr=(LR-_c)@_u
LENSP=[LR[np.argmin(_pr)]*0.65+_c*0.35,LR[np.argmax(_pr)]*0.65+_c*0.35]
add(Part('armLf','armL','F')).hole('lp1',LENSP[0],boss=3.0).hole('lp2',LENSP[1],boss=3.0);PARTS['armLf'].extra=[ART['armLf'][0].buffer(-1.0)]
add(Part('armLb','armL','M')).hole('sh',PIN['armL_a'],boss=5.5).hole('aLQ',[p['aLQx'],p['aLQy']]).hole('el',PIN['elL_a']).hole('lp1',LENSP[0]).hole('lp2',LENSP[1])
add(Part('armRb','armR','M')).hole('sh',PIN['armR_a'],boss=5.5).hole('aRQ',[p['aRQx'],p['aRQy']]).hole('el',PIN['elR_a']);PARTS['armRb'].extra=[ART['armRb'][0].buffer(-1.0)]
add(Part('collar','armR','F')).hole('sh',PIN['armR_a'],boss=5.5);PARTS['collar'].extra=[ART['collar'][0].buffer(-1.0)]
add(Part('fistL','fistL','F')).hole('el',PIN['elL_f']).hole('fLQ',[p['fLQx'],p['fLQy']]);PARTS['fistL'].extra=[ART['fistL'][0].buffer(-1.0)]
add(Part('fistR','fistR','F')).hole('el',PIN['elR_f']).hole('fRQ',[p['fRQx'],p['fRQy']]);PARTS['fistR'].extra=[ART['fistR'][0].buffer(-1.0)]
add(Part('legL','legL','D')).hole('piv',PIN['legL_b']).hole('lLQ',[p['lLQx'],p['lLQy']]);PARTS['legL'].extra=[ART['legL'][0].buffer(-1.0)]
add(Part('legR','legR','D')).hole('piv',PIN['legR_b']).hole('lRQ',[p['lRQx'],p['lRQy']]);PARTS['legR'].extra=[ART['legR'][0].buffer(-1.0)]
add(Part('braidL','braidL','D')).hole('piv',PIN['brL_b']).hole('bLQ',[p['bLQx'],p['bLQy']]);PARTS['braidL'].extra=[ART['braidL'][0].buffer(-1.0)]
add(Part('braidR','braidR','D')).hole('piv',PIN['brR_b']).hole('bRQ',[p['bRQx'],p['bRQy']]);PARTS['braidR'].extra=[ART['braidR'][0].buffer(-1.0)]
import pickle
VIS=pickle.load(open('/home/claude/mech/visible_art.pkl','rb'))
for b in ('legL','legR','braidL','braidR'): PARTS[b].extra=[VIS[b].buffer(1.5).intersection(ART[b][0].buffer(-0.8))]
# --- mechanism
VSpins_w=[np.array([EX['P'][:,0].mean()+3,-30.0]),np.array([EX['P'][:,0].mean()+19,-30.0])]
VSwall=[np.array([GPc[0]-2,GPc[1]+14]),np.array([GPc[0]+6,GPc[1]+14])]
import os as _os2
if _os2.path.exists('/home/claude/mech/vsguides.json'): VSwall=[np.array(v_,float) for v_ in json.load(open('/home/claude/mech/vsguides.json'))]
vsP=[np.array([q_[0],q_[1]-EX['P'][:,1].mean()]) for q_ in VSpins_w]   # vs frame at mean... vs frame origin (0,P.y(t)): fixed pins -> constant in vs frame
vsP=[np.array([q_[0],q_[1]-EX['P'][0,1]]) for q_ in VSpins_w]
add(Part('vs','vs','D')).slot('pin',L('vs',CP['vs'])).hole('cg1',vsP[0]).hole('cg2',vsP[1]).slot('wall',L('vs',np.repeat(VSwall[0][None],N,0))).slot('wall2',L('vs',np.repeat(VSwall[1][None],N,0)))
cg_w=[wpt_('vs',v) for v in vsP]
add(Part('car','car','D')).hole('P',[0,0]).hole('hG',[p['hGx'],p['hGy']]).slot('crank',L('car',CP['car'])).slot('g1',L('car',cg_w[0])).slot('g2',L('car',cg_w[1]))
_c=PARTS['car'];_sm={nm:(a_+b_)/2 for nm,a_,b_ in _c.slots}

_Wm=np.array([EX['W'][:,0].mean(),EX['W'][0,1]]);HSwall=[_Wm+np.array([4.,-10.]),np.array([GRc[0]-12.,-6.])]
import os as _os
if _os.path.exists('/home/claude/mech/hs2guides.json'):
    _gd=json.load(open('/home/claude/mech/hs2guides.json'));HSwall=[_Wm+np.array(_gd['d1'],float),_Wm+np.array(_gd['d2'],float)]
add(Part('hs2','hs2','D')).hole('W',[0,0]).slot('crank',L('hs2',CP['hs2'])).slot('g1',L('hs2',np.repeat(HSwall[0][None],N,0))).slot('g2',L('hs2',np.repeat(HSwall[1][None],N,0)))
_h=PARTS['hs2'];_sm={nm:(a_+b_)/2 for nm,a_,b_ in _h.slots}

PARTS['armLb'].extra=[Point(*PIN['armL_a']).buffer(15.0,48)]
try:
    _R=pickle.load(open('/home/claude/mech/routes.pkl','rb'))
except Exception: _R={}
if '_hid_armLb' in _R: PARTS['armLb'].extra=[Point(*PIN['armL_a']).buffer(15.0,48).intersection(_R['_hid_armLb'].buffer(-0.5))]

add(Part('rock','rock','D')).hole('piv',[0,0],boss=5.5).hole('kU',[p['kUx'],p['kUy']]).hole('bLG',[p['bLGx'],p['bLGy']]).hole('bRG',[p['bRGx'],p['bRGy']])
for k,(a,b) in LINKS.items():
    Ln=np.linalg.norm(TR_[b][0]-TR_[a][0]);add(Part(k,k,'D')).hole(a,[0,0]).hole(b,[Ln,0])
DISC={}
for k,(g,r) in ECC.items():
    O={'GL':GLc,'GR':GRc}[g];c0=rotm(-np.radians(POSE[g][0,2]))@(CP[r][0]-O);e=np.linalg.norm(c0);rd=e+4.5;DISC[r]=rd
    pt=add(Part(k,k,'D'));pt.extra=[Point(*c0).buffer(rd,48)];pt.hole('shaft',[0,0],r=1.5,boss=0.1)
for k,b in RODS.items():
    Ln=np.linalg.norm(TR_[b][0]-CP[k][0]);rd=DISC[k];pt=add(Part(k,k,'D'));pt.extra=[Point(0,0).buffer(rd+3.0,48)];pt.cut=[Point(0,0).buffer(rd+0.25,48)];pt.hole(b,[Ln,0])
    pt.bars=[LineString([(rd+1,0),(Ln,0)]).buffer(BARW/2-1,16)]
for k,(g,r) in CRK.items():
    O={'GL':GLc,'GR':GRc,'GP':GPc}[g];c0=rotm(-np.radians(POSE[g][0,2]))@(CP[r][0]-O)
    if k=='crkVS': add(Part(k,k,'D')).hole('shaft',[0,0],r=1.5,boss=4.5).hole('pin',c0,r=0.95,boss=3.0)   # 2 mm steel pin: crank radius only 3.8 mm
    else: add(Part(k,k,'D')).hole('shaft',[0,0],r=1.5,boss=4.5).hole('pin',c0,r=1.5,boss=3.5)
PARTS['vs'].slotw['pin']=2.2
for _k,_l in _R.items():
    if _k.startswith('_') or _k not in PARTS: continue
    PARTS[_k].route=None;PARTS[_k].mst=False;PARTS[_k].bars=[LineString(l_).buffer(BARW/2,16) for l_ in _l]
if __name__=='__main__':
    for k,v in PARTS.items():
        P,C=v.poly();print('%-7s zone %s area %7.1f holes %d slots %d'%(k,v.zone,P.area,len(v.holes),len(v.slots)))
