import cv2,numpy as np,sys,json
sys.path.insert(0,'/home/claude/gpt');import ai_fit as A;from jobs import JOBS,comp_k
from regen import gentle
n=sys.argv[1];pad=float(sys.argv[2]);i,k,tp,x2=JOBS[n];S=comp_k(i,k);T=cv2.imread(tp,-1).astype(np.float32)
if not x2: T=cv2.resize(T,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
py,px=int(T.shape[0]*pad),int(T.shape[1]*pad);Tp=cv2.copyMakeBorder(T,py,py,px,px,cv2.BORDER_CONSTANT,0)
H=np.array([[1,0,px],[0,1,py],[0,0,1]])@np.load('H_%s.npy'%n)
w0=cv2.warpPerspective(S,H,(Tp.shape[1],Tp.shape[0]),flags=cv2.INTER_CUBIC)
# gentle flow only where the target silhouette is not touching the old canvas border
w1=gentle(w0,Tp)
edge=np.zeros(Tp.shape[:2],np.float32);edge[py:-py,px:-px]=1;edge=cv2.GaussianBlur(1-cv2.erode(edge,np.ones((3,3)))*0,(0,0),1)
print(n,'iou',A.iou(w1,Tp))
cv2.imwrite('w_%s.png'%n,w1.clip(0,255).astype(np.uint8))
json.dump(dict(pad=pad),open('pad_%s.json'%n,'w'))
