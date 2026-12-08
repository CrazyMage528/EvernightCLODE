# visible parts of leg & braid arts (in body frames)
import sys;sys.path.insert(0,'/home/claude/mech')
from v3geom import *
import cover2  # extended fists in artsil.SIL (for front cover)
from artsil import world_sil
from shapely.geometry import box as sbox
FRONTS={'legL':['лист_коса_Л','лист_коса_П','накладка','p_платье_wb','линза','g_голова','g_рука_Л','g_рука_П','g_воротник'],
        'braidL':['накладка','p_платье_wb','линза','g_голова','g_рука_Л','g_рука_П','g_воротник']}
FRONTS['legR']=FRONTS['legL'];FRONTS['braidR']=FRONTS['braidL'];FRONTS['armRb']=['p_платье_wb','линза','g_голова','g_рука_Л','g_рука_П','g_воротник']
BOXP=sbox(-62,-44,62,-10)
def visible(body):
    A=ART[body][0];acc=[]
    for i in range(N):
        cov=unary_union([world_sil(n,i) for n in FRONTS[body]]+[BOXP])
        x,y,a=POSE[body][i];W=affinity.translate(affinity.rotate(A,a,origin=(0,0)),x,y);v=W.difference(cov)
        if v.is_empty: continue
        acc.append(affinity.rotate(affinity.translate(v,-x,-y),-a,origin=(0,0)))
    return unary_union(acc)
if __name__=='__main__':
    import pickle;R={}
    for b in ('legL','legR','braidL','braidR','armRb'):
        v=visible(b);R[b]=v;print(b,'art area',round(ART[b][0].area),'visible',round(v.area),v.bounds)
    pickle.dump(R,open('visible_art.pkl','wb'))
