import sys,json,numpy as np,cv2
sys.path.insert(0,'/home/claude/p');import fit as Fm
exec(open('/home/claude/g/place.py').read().split("if __name__")[0])
def ncc_place(name,driver,frames,region,scales=(0.75,1.35,10),up=3,ang_step=4,verbose=False,sub=None):
    t=cv2.imread('/home/claude/g/g_%s.png'%name,cv2.IMREAD_UNCHANGED).astype(np.float32);h,w=t.shape[:2]
    locs=[]
    for i in frames:
        g=cv2.imread('/home/claude/v2/st/%02d.png'%(i+1));x0,y0,x1,y1=region
        G=cv2.resize(g[y0:y1,x0:x1],None,fx=up,fy=up,interpolation=cv2.INTER_CUBIC).astype(np.float32)
        import io,contextlib
        with contextlib.redirect_stdout(io.StringIO()) as so:
            H=Fm.search_init(t,G,scales=np.geomspace(*scales),angles=range(-180,180,ang_step),rect=False,sub=sub)
        A=H[:2,:2];sc=np.sqrt(abs(np.linalg.det(A)))/up;ang=-np.degrees(np.arctan2(A[1,0]-A[0,1],A[0,0]+A[1,1]))
        c=(H@np.array([w/2,h/2,1]))[:2]/up+[x0,y0]
        ncc=float(so.getvalue().split('ncc ')[1].split()[0])
        cx,cy,a=F.D[driver][i];dd=Rimg(a).T@(c-[cx,cy])
        locs.append([dd[0],dd[1],ang-a,np.log(sc),np.log(sc),ncc])
        if verbose: print(i,np.round(locs[-1],3))
    L=np.array(locs);good=L[:,5]>=np.percentile(L[:,5],30)
    p=np.median(L[good,:5],0)
    print(name,'frames',len(L),'ncc median %.3f'%np.median(L[:,5]),'spread(px,px,deg)',L[good,:3].std(0).round(2),'p',np.round(p,3))
    return p.tolist(),L
