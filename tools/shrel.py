import numpy as np,json,cv2,sys
sys.path.insert(0,'/home/claude/p');import shoulder as S
res=np.load('/tmp/scr_H.npy',allow_pickle=True).item();AR=json.load(open('/tmp/arms_place.json'))
def sim(src_pt,dst_pt,ang_ccw,s):
    R=s*S.Rimg(ang_ccw);return np.vstack([np.hstack([R,(np.array(dst_pt)-R@src_pt)[:,None]]),[0,0,1]])
# hand-identified anchors in screenshot d587bb00 (head-off frame of the real figure):
#  lens: right end of its dark edge line (sprite 325,70) -> (352,329); line turns -54deg -> -14deg
#  plate: keyhole centre (sprite 118,173) -> (533,273); long edge 122deg -> 181deg
SH={'линза':dict(M=sim([325,70],[352,329],-40,0.40),arm='рука_Л',fist='fistL',lever='armL'),
    'накладка':dict(M=sim([118,173],[533,273],-59,0.41),arm='рука_П',fist='fistR',lever='armR')}
out={}
for n,d in SH.items():
    Ha=np.diag([0.5,0.5,1])@res[d['arm']];Rel=np.linalg.inv(Ha)@d['M']
    t=cv2.imread('/home/claude/g/g_%s.png'%n,-1);h,w=t.shape[:2]
    pa=AR[d['arm']]['p'];ha,wa=cv2.imread('/home/claude/g/g_%s.png'%d['arm'],-1).shape[:2]
    L=[]
    for i in range(54):
        cx,cy,a=S.D[d['fist']][i];c=np.array([cx,cy])+S.Rimg(a)@np.array(pa[:2]);s=np.exp(pa[3]);R=s*S.Rimg(pa[2]+a)
        A=np.vstack([np.hstack([R,(c-R@[wa/2,ha/2])[:,None]]),[0,0,1]])@Rel
        cc=(A@[w/2,h/2,1])[:2];sc=np.sqrt(abs(np.linalg.det(A[:2,:2])));ang=-np.degrees(np.arctan2(A[1,0],A[0,0]))
        X,Y,b=S.D[d['lever']][i];dd=S.Rimg(b).T@(cc-[X,Y]);L.append([dd[0],dd[1],(ang-b+180)%360-180,np.log(sc)])
    L=np.array(L);m=np.median(L,0);print(n,d['lever'],'p',np.round(m,2),'spread vs arm',np.round(L.std(0),2))
    out[n]=dict(driver=d['lever'],p=[*m[:3],m[3],m[3]])
json.dump(out,open('/tmp/sh_place.json','w'),ensure_ascii=False)
