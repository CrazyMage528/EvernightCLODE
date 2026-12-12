import cv2,numpy as np,glob,json
def eyes(f):
    hsv=cv2.cvtColor(f,cv2.COLOR_BGR2HSV);red=(((hsv[...,0]<10)|(hsv[...,0]>165))&(hsv[...,1]>110)&(hsv[...,2]>150)).astype(np.uint8)
    red=cv2.morphologyEx(red,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    n,lb,st,cen=cv2.connectedComponentsWithStats(red);c=[(st[i,4],cen[i]) for i in range(1,n) if st[i,4]>120]
    c.sort(key=lambda t:-t[0]);best=None
    for i in range(min(6,len(c))):
        for j in range(i+1,min(6,len(c))):
            a,b=c[i],c[j];dy=abs(a[1][1]-b[1][1]);dx=abs(a[1][0]-b[1][0])
            if dy<0.35*dx and 60<dx<400 and min(a[0],b[0])>0.5*max(a[0],b[0]):
                if best is None or a[0]+b[0]>best[0]: best=(a[0]+b[0],a[1],b[1])
    if best is None: return None
    L,R=sorted([best[1],best[2]],key=lambda p:p[0]);return np.array(L),np.array(R)
def column(f,L,R):
    ed=np.linalg.norm(R-L);ec=(L+R)/2;u=(R-L)/ed;dn=np.array([-u[1],u[0]])   # head 'down' direction
    prof=[]
    for t in np.arange(0.35*ed,1.45*ed,1.0):
        p=ec+dn*t;x,y=int(round(p[0])),int(round(p[1]))
        if not(0<=y<f.shape[0] and 0<=x<f.shape[1]): break
        b,g,r=[int(v) for v in f[y,x]];S=b+g+r
        k='D' if S<330 else ('F' if (S>600 and r-g<32) else ('N' if r-g>=32 else '?'))
        prof.append((t/ed*200,k))
    return prof,ed
def chin_v(prof):
    # skip the mouth (first dark run after 0.35 ed), then face run; chin = end of the last long 'F' run before the first 'N' run; V = first 'D' after the N run
    ks=''.join(k for _,k in prof);ts=[t for t,_ in prof]
    i=ks.find('NNNN',int(0.15*len(ks)))
    if i<0: return None
    j=i
    while j<len(ks) and ks[j] in 'N?': j+=1
    return ts[i],ts[j] if j<len(ks) else None
if __name__=='__main__':
  out=[]
  for fn in sorted(glob.glob('/home/claude/phys2/*.png')):
      f=cv2.imread(fn);e=eyes(f)
      if e is None: continue
      prof,ed=column(f,*e);r=chin_v(prof)
      if r is None or r[1] is None: continue
      out.append((fn.split('/')[-1],round(ed),round(r[0]),round(r[1]),round(r[1]-r[0])))
  for o in out: print(o)
  g=np.array([o[4] for o in out]);c=np.array([o[2] for o in out]);v=np.array([o[3] for o in out])
  print('frames',len(out),'chin (eye-dist=200 units below eye line) median %d range %d..%d ; V median %d range %d..%d ; gap median %d range %d..%d'%(np.median(c),c.min(),c.max(),np.median(v),v.min(),v.max(),np.median(g),g.min(),g.max()))
