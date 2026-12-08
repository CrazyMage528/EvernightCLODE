import sys,os;sys.path.insert(0,'/home/claude/mech')
os.environ['NOROUTE']='1'
import numpy as np,json
from PIL import Image
import v5sim as M
from artsil import P as AP,K
N=M.N;rot=M.rot
q=np.array([M.P0[k] for k in M.KEYS]);OUT,EX=M.simulate(q)
def comp(o,off): return np.array([[*(o[i,:2]+rot(np.radians(o[i,2]))@np.array(off)),o[i,2]] for i in range(N)])
DRV={'g_голова':comp(OUT['head'],(-6.7,-30.54)),'g_воротник':OUT['armR']}
def place(n):
    f=AP['parts'][n];p=f['p'];k=0.5 if f['x2'] else 1.0;sx=float(np.exp(p[3]))*K*k;sy=float(np.exp(p[4]))*K*k
    im=Image.open(f['img']);w,h=im.size;fx=-1 if f['flip'] else 1
    return dict(sx=sx,sy=sy,w=w,h=h,fx=fx,ang=p[2],cb=np.array([p[0]*K,-p[1]*K]),img=f['img'])
PL={n:place(n) for n in DRV}
def px2drv(n,P):
    a=PL[n];u=a['fx']*a['sx']*(P[:,0]-a['w']/2);v=-a['sy']*(P[:,1]-a['h']/2);A=np.radians(a['ang']);c,s=np.cos(A),np.sin(A)
    return np.c_[a['cb'][0]+c*u-s*v,a['cb'][1]+s*u+c*v]
def drv2px(n,X):
    a=PL[n];A=np.radians(a['ang']);c,s=np.cos(A),np.sin(A);d=X-a['cb'];u=c*d[:,0]+s*d[:,1];v=-s*d[:,0]+c*d[:,1]
    return np.c_[u/(a['fx']*a['sx'])+a['w']/2,-v/a['sy']+a['h']/2]
def px2world(n,P,i):
    d=DRV[n][i];X=px2drv(n,P);return d[:2]+X@rot(np.radians(d[2])).T
def world2px(n,Wp,i):
    d=DRV[n][i];X=(Wp-d[:2])@rot(np.radians(d[2]));return drv2px(n,X)
def collar_to_head_px(P,i): return world2px('g_голова',px2world('g_воротник',P,i),i)
