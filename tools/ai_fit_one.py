import cv2,numpy as np,sys,json
sys.path.insert(0,'/home/claude/gpt');import ai_fit as A;from jobs import JOBS,comp_k
from regen import gentle
n=sys.argv[1];i,k,tp,x2=JOBS[n];S=comp_k(i,k);T=cv2.imread(tp,-1).astype(np.float32)
if not x2: T=cv2.resize(T,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
H,b=A.search(S,T);H=A.ecc_refine(S,T,H)
w0=cv2.warpPerspective(S,H,(T.shape[1],T.shape[0]),flags=cv2.INTER_CUBIC);w1=gentle(w0,T)
r=dict(score=round(float(b[0]),3),flip=bool(b[2]),iou_affine=round(float(A.iou(w0,T)),3),iou_final=round(float(A.iou(w1,T)),3),lines=A.lineerr(w1,T))
print(n,r);json.dump(r,open('res_%s.json'%n,'w'),ensure_ascii=False)
cv2.imwrite('w_%s.png'%n,w1.clip(0,255).astype(np.uint8));np.save('H_%s.npy'%n,H)
