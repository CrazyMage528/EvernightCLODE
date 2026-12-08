import sys,json,numpy as np,cv2
exec(open('/home/claude/vref/align_ref.py').read().split('res={}')[0])
frames=list(range(0,54,2));G={}
for i in frames:
    sim=simimg(i)[80:600,395:915];ref=cv2.imread('/home/claude/vref/v%02d.png'%i).astype(np.float32)
    g1=cv2.GaussianBlur(cv2.cvtColor(sim[...,:3].astype(np.uint8),cv2.COLOR_BGR2GRAY),(0,0),2).astype(np.float32)
    g2=cv2.GaussianBlur(cv2.cvtColor(ref.astype(np.uint8),cv2.COLOR_BGR2GRAY),(0,0),2).astype(np.float32)
    m=cv2.erode((sim[...,3]>128).astype(np.uint8),np.ones((5,5),np.uint8));G[i]=(g1,g2,m)
def ecc(i,W0):
    g1,g2,m=G[i]
    try: c,W=cv2.findTransformECC(g1,g2,W0.copy(),cv2.MOTION_AFFINE,(3,300,1e-6),m,5);return c,W
    except cv2.error: return -1,W0
def tosim(W):
    A=W[:,:2];s=np.sqrt(abs(np.linalg.det(A)));a=np.arctan2(A[1,0]-A[0,1],A[0,0]+A[1,1]);R=s*np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    return np.hstack([R,W[:,2:]]).astype(np.float32)
res={};start=20;W=np.eye(2,3,dtype=np.float32);c,W=ecc(start,W);res[start]=(c,tosim(W))
idx=frames.index(start)
for direction in (1,-1):
    Wp=res[start][1]
    for n in range(1,len(frames)):
        i=frames[(idx+direction*n)%len(frames)]
        if i in res: break
        c,W=ecc(i,Wp);Ws=tosim(W)
        # reject jumps
        if c<0.5 or np.abs(Ws[:,2]-Wp[:,2]).max()>15: c2,W2=ecc(i,Wp);Ws=Wp if c2<0.5 else tosim(W2);c=max(c,c2)
        res[i]=(c,Ws);Wp=Ws
P6=np.array([[res[i][1][0,0],res[i][1][1,0],res[i][1][0,2],res[i][1][1,2]] for i in frames])
# circular smoothing (window 5)
K=np.array([1,2,3,2,1.]);K/=K.sum();Ps=np.array([np.sum([K[j]*P6[(n+j-2)%len(frames)] for j in range(5)],0) for n in range(len(frames))])
out={}
for n,i in enumerate(frames):
    a,b,tx,ty=Ps[n];out[i]=[[a,-b,tx],[b,a,ty]]
    print(i,'cc %.3f'%res[i][0],'scale %.3f ang %.1f shift %.1f %.1f'%(np.hypot(a,b),np.degrees(np.arctan2(b,a)),tx,ty))
json.dump(out,open('/tmp/ref_align2.json','w'))
