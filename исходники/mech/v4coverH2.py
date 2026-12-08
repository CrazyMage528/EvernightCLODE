import sys,json,cv2;sys.path.insert(0,'/home/claude/mech')
import numpy as np
exec(open('/home/claude/mech/cover2.py').read().split("if __name__=='__main__':")[0])
from cover import BOX
from shapely.geometry import box as _sb
# COLLAR on the head: collar art rigid with the head art (mean author relative pose)
_rH=np.array([-0.24994609,-18.26559893,-9.7528542])
def _R(a): a=np.radians(a);c,s_=np.cos(a),np.sin(a);return np.array([[c,-s_],[s_,c]])
_hn=np.array(D['headN']);D['collarH']=np.array([[*(_hn[i,:2]+_R(_hn[i,2])@_rH[:2]),_hn[i,2]+_rH[2]] for i in range(N)])
SIL['g_воротник']=('collarH',SIL['g_воротник'][1])
import importlib,artsil as _as
_plain={}
exec(open('/home/claude/mech/artsil.py').read().split("if __name__")[0],_plain)
for _n in ('g_рука_Л','g_рука_П'): SIL[_n]=_plain['SIL'][_n]     # real fist arts, no elbow extension
BOXONLY=_sb(*BOX)
def masks2(names,panel):
    out=np.zeros((N,HPX,WPX),np.uint8)
    for i in range(N):
        g=unary_union([world_sil(n,i) for n in names]);m=rast(g)|rast(BOXG if panel else BOXONLY);out[i]=m
    return out
COL=['g_воротник'];FR=['g_рука_П']+COL;FL=['g_рука_Л']+FR;HD=['g_голова']+FL;LN=['линза']+HD;TO=['p_платье_wb']+LN;LG=['лист_нога_Л','лист_нога_П']+TO
G4={'COLLAR':(COL,0),'FISTR':(FR,0),'FISTL':(FL,0),'HEAD':(HD,0),'LENS':(LN,0),'TORSO':(TO,0),'LEGS':(LG,0),
    'BACKLEVER':(LG,1),'NAKL':(['накладка']+LG,1),'BRAIDS':(['лист_коса_Л','лист_коса_П','накладка']+LG,1),'ALL':(['лист_коса_Л','лист_коса_П','накладка']+LG,1)}
F={}
for k,(v,pn) in G4.items():
    M=masks2(v,pn);F[k]=np.array([sdf(M[i]) for i in range(N)]);print(k,'done',flush=True)
np.savez_compressed('/home/claude/mech/sdf4H2.npz',**F)
