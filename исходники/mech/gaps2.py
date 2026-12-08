import sys,json,cv2;sys.path.insert(0,'/home/claude/mech')
from cover import *
from onedof import pin_body
M=load_masks()
def uni(names): 
    m=np.zeros_like(M['box'])
    for n in names: m|=M[n]
    return m
def dil(m,mm): k=int(round(mm/RES));ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1));return np.array([cv2.dilate(x,ker) for x in m])
def inside(mask,i,P):
    P=np.atleast_2d(P);u=np.round((P[:,0]-X0)/RES).astype(int);v=np.round((Y1-P[:,1])/RES).astype(int);ok=(u>=0)&(u<WPX)&(v>=0)&(v<HPX)
    r=np.zeros(len(P),bool);r[ok]=mask[i][v[ok],u[ok]]>0;return r
def gapmask(art,drv,blockers,er=1.5,dl=1.5,step=0.5):
    own=unary_union([SIL[n][1] for n in art]).buffer(-er);x0,y0,x1,y1=own.bounds
    xs,ys=np.meshgrid(np.arange(x0,x1,step),np.arange(y0,y1,step));X=xs.ravel();Y=ys.ravel()
    from shapely import contains_xy
    ok=contains_xy(own,X,Y);B=dil(uni(blockers),dl)
    for i in range(N):
        d=D[drv][i];c,s=np.cos(np.radians(d[2])),np.sin(np.radians(d[2]));P=np.c_[d[0]+c*X-s*Y,d[1]+s*X+c*Y]
        ok&=~inside(B,i,P)
    return X[ok],Y[ok]
COMMON=['g_голова','p_платье_wb','линза','накладка','лист_коса_Л','лист_коса_П','лист_нога_Л','лист_нога_П']
if __name__=='__main__':
    res={}
    for b,art,bl in (('fistL',['g_рука_Л'],COMMON),('fistR',['g_рука_П'],COMMON+['g_рука_Л'])):
        X,Y=gapmask(art,b,bl);res[b]=np.c_[X,Y].tolist();print(b,'gap pts',len(X),'bounds',X.min() if len(X) else None,X.max() if len(X) else None,Y.min() if len(X) else None,Y.max() if len(X) else None)
    json.dump(res,open('fistgaps.json','w'))
    # elbow coverage
    from v3pose import W2,PIN
    for b,ab,pa in (('fistL','armL','elL_a'),('fistR','armR','elR_a')):
        E=W2(ab,PIN[pa]);H=uni(['g_голова']);F=uni(['g_рука_Л','g_рука_П','g_воротник'])
        inH=np.array([inside(H,i,E[i])[0] for i in range(N)]);cov=np.array([inside(F,i,E[i])[0] for i in range(N)])
        print(b,'elbow: frames inside head art',inH.sum(),' covered by fists/collar',cov.sum(),'of',N)
