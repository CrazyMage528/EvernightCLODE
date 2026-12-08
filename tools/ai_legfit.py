import sys,json,numpy as np,cv2
from scipy.optimize import minimize
sys.path.insert(0,'/home/claude/vref');sys.argv=['x','/home/claude/v2/final_gpt.json'];exec(open('/home/claude/vref/ov.py').read())
frames=list(range(0,54,2))
DT={}
for i in frames:
    g=frame(i);L=cv2.cvtColor(g,cv2.COLOR_BGR2LAB)[...,0]
    lines=((L<120)&(g.sum(-1)>0)).astype(np.uint8)
    DT[i]=np.minimum(cv2.distanceTransform(1-lines,cv2.DIST_L2,3),12)
def contour_pts(k):
    s=spr(k);m=(s[...,3]>128).astype(np.uint8);cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    c=max(cs,key=len)[:,0].astype(float);h,w=m.shape;return c,(w,h)
def cost(p,k,pts,wh,band=(495,522)):
    tot=[];d=P[k]['driver']
    for i in frames:
        cx,cy,a=S.D[d][i];c=np.array([cx,cy])+S.Rimg(a)@np.array(p[:2]);R=np.exp(p[3])*S.Rimg(p[2]+a)
        q=(pts-np.array(wh)/2)@R.T+c
        sel=(q[:,1]>band[0])&(q[:,1]<band[1])&(q[:,0]>0)&(q[:,0]<1279)
        if sel.sum()<5: tot.append(12);continue
        qq=q[sel].astype(int);tot.append(DT[i][qq[:,1],qq[:,0]].mean())
    return float(np.mean(tot))
res={}
for k,init in (('лист_нога_Л',None),('лист_нога_П',None)):
    pts,wh=contour_pts(k);p0=np.array(P[k]['p'][:4],float)
    best=None
    for dx in (-40,-20,0,20):   # coarse start grid on x (legs can be far off)
        for sc in (0.0,0.15,0.3):
            q=p0+[dx,0,0,sc];c=cost(q,k,pts,wh)
            if best is None or c<best[0]: best=(c,q)
    r=minimize(lambda q:cost(q,k,pts,wh),best[1],method='Powell',options=dict(xtol=0.05,ftol=1e-4,maxiter=3000))
    print(k,'start cost',round(cost(p0,k,pts,wh),2),'grid',round(best[0],2),'final',round(r.fun,2),'p old',np.round(p0,2),'new',np.round(r.x,2),'scale x',round(float(np.exp(r.x[3]-p0[3])),3))
    res[k]=[*r.x.tolist(),float(r.x[3])]
json.dump(res,open('/tmp/legs_fit.json','w'),ensure_ascii=False)
