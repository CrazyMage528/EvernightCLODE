import cv2,numpy as np,sys,json,time
sys.path.insert(0,'/home/claude/gpt');from ai_fit import *
from jobs import JOBS,comp_k
if __name__=='__main__':
    res=json.load(open('/home/claude/gpt/res.json')) if len(sys.argv)>2 else {}
    for name in sys.argv[1].split(','):
      i,k,tp,x2=JOBS[name];t0=time.time()
      S=comp_k(i,k);T=cv2.imread(tp,-1).astype(np.float32)
      if not x2: T=cv2.resize(T,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
      print(name,'src',S.shape,'tgt',T.shape)
      H,b=search(S,T);H=ecc_refine(S,T,H)
      w0=cv2.warpPerspective(S,H,(T.shape[1],T.shape[0]),flags=cv2.INTER_CUBIC)
      w1,_=flow_stretch(w0,T)
      r=dict(score=round(b[0],3),flip=bool(b[2]),iou_affine=round(iou(w0,T),3),iou_final=round(iou(w1,T),3),lines_affine=lineerr(w0,T),lines_final=lineerr(w1,T),sec=round(time.time()-t0))
      print(' ',r);res[name]=r
      cv2.imwrite('/home/claude/gpt/w_%s.png'%name,w1.clip(0,255).astype(np.uint8));cv2.imwrite('/home/claude/gpt/w0_%s.png'%name,w0.clip(0,255).astype(np.uint8))
      np.save('/home/claude/gpt/H_%s.npy'%name,H)
  json.dump(res,open('/home/claude/gpt/res.json','w'),ensure_ascii=False,indent=1)
