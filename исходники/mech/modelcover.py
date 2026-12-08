# per-frame masks of art attached to our model's bodies (rigid art on plates), at model poses
import sys,json,cv2;sys.path.insert(0,'/home/claude/mech')
from v3geom import *
import cover2  # extended fist arts
import artsil
from cover import rast,RES,X0,Y0,X1,Y1,WPX,HPX,BOX,BOXG
ARTB={'torso':('p_платье_wb','torso',(0,0)),'head':('g_голова','head',(-6.7,-30.54)),'armLf':('линза','armL',(0,0)),'armRb':('накладка','armR',(0,0)),
      'collar':('g_воротник','armR',(0,0)),'fistL':('g_рука_Л','fistL',(0,0)),'fistR':('g_рука_П','fistR',(0,0)),'legL':('лист_нога_Л','legL',(1.56,0.2)),
      'legR':('лист_нога_П','legR',(0,0)),'braidL':('лист_коса_Л','braidL',(0,0)),'braidR':('лист_коса_П','braidR',(0,0))}
def art_body(b):
    n,pose,off=ARTB[b];return affinity.translate(artsil.SIL[n][1],*off)
def build():
    M={}
    for b,(n,pose,off) in ARTB.items():
        g0=art_body(b);arr=np.zeros((N,HPX,WPX),np.uint8)
        for i in range(N):
            x,y,a=POSE[pose][i];arr[i]=rast(affinity.translate(affinity.rotate(g0,a,origin=(0,0)),x,y))
        M[b]=arr;print(b,flush=True)
    bx=rast(BOXG);M['box']=np.repeat(bx[None],N,0)
    np.savez_compressed('modelmasks.npz',**M)
if __name__=='__main__': build()
