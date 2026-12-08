# per-coupling design-rule fit for v5 (parents taken from the current full simulation)
import sys,json,os;sys.path.insert(0,'/home/claude/mech')
import numpy as np
from scipy.optimize import least_squares
import v5sim as M
from load import D,N,t,world
rot=M.rot;tw=M.to_world;PIN=M.PIN
mode=sys.argv[1];seed=int(sys.argv[2]) if len(sys.argv)>2 else 0
P=json.load(open(M.QF));q=np.array([P[k] for k in M.KEYS]);OUT,EX=M.simulate(q);p=M.mirror(P)
PAR={'head':('torso','head_t'),'armL':('torso','armL_t'),'armR':('torso','armR_t'),'fistL':('armL','elL_a'),'fistR':('armR','elR_a'),
     'legL':('world','legL_w'),'legR':('world','legR_w'),'braidL':('head','brL_h'),'braidR':('head','brR_h')}
USEAUTH=os.environ.get('USEAUTH','1')=='1'
def hpose(h,i,ex=EX):
    if USEAUTH and h in ('head','armL','armR','torso'): return D[h][i]
    if USEAUTH and h=='torsoB': return D['torso'][i]
    return M.frame_pose(h,OUT,ex,i)
def tl(pose,w): return rot(-np.radians(pose[2]))@(np.asarray(w)-pose[:2])
def sim_child(c,Qb,G,L,ex=EX,parent=None):
    par,pp=PAR[c];a=np.zeros((N,3));M.V.TR.clear();M.V.VIOL[0]=0
    for i in range(N):
        pv=PIN[pp] if par=='world' else tw((parent if parent is not None else (D[par] if USEAUTH else OUT[par]))[i],PIN[pp])
        a[i],_=M.solve_link(pv,PIN[M.PIVK[c]],Qb,tw(hpose(M.HOLD[c],i,ex),G),L,world(c,Qb)[i])
    return a,np.array(M.V.TR),M.V.VIOL[0]
def err_child(c,a):
    e=[np.array([tw(a[i],pt) for i in range(N)])-world(c,np.array(pt,float)) for pt in M.EV[c]];return np.concatenate([z.ravel() for z in e])
def conc_child(c,a,Qb,G,ex=EX):
    out=dict(OUT);out[c]=a;pp=M.mirror(dict(p));k=M.PREF[c];pp.update({k+'Qx':Qb[0],k+'Qy':Qb[1],k+'Gx':G[0],k+'Gy':G[1]})
    pin,samp,fr,pg,gg,L_=M.feature_paths(c,out,ex,pp)
    r=[np.maximum(0,np.array([M.sd4(pg,i,pin[i])[0] for i in range(0,N,2)])+M.MPIN)]
    r+=[np.maximum(0,M.sd4(gg,i,np.array([tw(fr[i],s_) for s_ in samp]))+M.MSLOT) for i in range(0,N,3)]
    if c in ('legL','legR') and M.HOLD[c] in ('car','bar','rod','torsoB'):
        sub=pin[::4];r+=[np.maximum(0,M.sd4('LEGS',i,sub)+M.MSLOT) for i in range(0,N,3)]
    return np.concatenate(r),np.ptp(L_,0).max()
def rule_child(c,Qb,L,a=None):
    K=PIN[M.PIVK[c]];r=[3*max(0,np.hypot(*(np.asarray(Qb)-K))-M.LEVMAX[c]),20*max(0,10-L),0.3*max(0,L-150)]
    if c in ('legL','legR') and a is not None:
        Qw=np.array([tw(a[i],Qb) for i in range(N)]);r.append(3*(np.maximum(0,Qw[:,0]+3).max() if c=='legL' else np.maximum(0,3-Qw[:,0]).max()))
    return np.array(r)
def circ(Pl):
    x,y=Pl[:,0],Pl[:,1];A=np.c_[2*x,2*y,np.ones(N)];s=np.linalg.lstsq(A,x*x+y*y,rcond=None)[0];G=s[:2];L=np.sqrt(max(s[2]+G@G,1e-6))
    if L>140: m=Pl.mean(0);u,sv,vt=np.linalg.svd(Pl-m);G=m+vt[1]*140;L=140.0
    return G,L,np.abs(np.linalg.norm(Pl-G,axis=1)-L).max()
def grid(c,orient,around,R=30,step=2.5):
    """candidate (Qb,G,L) for coupling c. A: Q on child near 'around' (child frame); B: G on holder near 'around' (holder frame)"""
    rows=[]
    for dx in np.arange(-R,R+0.1,step):
        for dy in np.arange(-R,R+0.1,step):
            pt=np.asarray(around)+np.array([dx,dy])
            if orient=='A':
                Qb=pt;W=world(c,Qb);Pl=np.array([tl(hpose(M.HOLD[c],i),W[i]) for i in range(N)]);G,L,res=circ(Pl)
            else:
                G=pt;W=np.array([tw(hpose(M.HOLD[c],i),G) for i in range(N)]);Pl=np.array([tl(D[c][i],W[i]) for i in range(N)]);Qb,L,res=circ(Pl)
            lev=max(np.hypot(*(np.asarray(Qb)-PIN[M.PIVK[c]])),5)
            # transmission estimate on the author poses: lever (pivot->pin) vs link (pin->slot centre)
            Kw=world(c,PIN[M.PIVK[c]]);Qw=world(c,np.asarray(Qb,float));Gw=np.array([tw(hpose(M.HOLD[c],i),G) for i in range(N)])
            u=Qw-Kw;v=Qw-Gw;trm=(np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])/np.maximum(np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1),1e-9)).min()
            rows.append((res/lev+(0.5 if trm<0.42 else 0),np.asarray(Qb,float),np.asarray(G,float),L))
    rows.sort(key=lambda z:z[0]);return rows
def refine(c,x0,cw=3.0,nfev=80):
    def f(x):
        a,tr,vi=sim_child(c,x[:2],x[2:4],x[4]);cc,trav=conc_child(c,a,x[:2],x[2:4])
        return np.r_[err_child(c,a)*M.WT[c],25*np.maximum(0,float(os.environ.get('TMIN','0.40'))-tr),10*vi,cw*cc,rule_child(c,x[:2],x[4],a),1.0*max(0,trav-25)]
    s=least_squares(f,x0,max_nfev=nfev);a,tr,vi=sim_child(c,s.x[:2],s.x[2:4],s.x[4]);cc,trav=conc_child(c,a,s.x[:2],s.x[2:4])
    e=np.linalg.norm(err_child(c,a).reshape(-1,2),axis=1).max();ang=np.abs((a[:,2]-D[c][:,2]+180)%360-180).max()
    return s.x,e,ang,tr.min(),vi,cc.max(),trav
def run_single(c,around,R=30,top=int(os.environ.get('TOP','14'))):
    rows=grid(c,M.ORIENT[c],around,R);best=None;seen=[]
    for z in rows:
        key=z[1] if M.ORIENT[c]=='A' else z[2]
        if any(np.linalg.norm(key-s_)<5 for s_ in seen): continue
        seen.append(key)
        if len(seen)>top: break
        x,e,ang,tmin,vi,cm,trav=refine(c,np.r_[z[1],z[2],z[3]])
        ok=tmin>=0.38 and vi<0.01
        sc=e+2*cm+(0 if ok else 50)
        print('  %s cand Q %s G %s L %.1f -> err %.2f mm ang %.2f tmin %.2f conc %.2f trav %.1f %s'%(c,x[:2].round(1),x[2:4].round(1),x[4],e,ang,tmin,cm,trav,'' if ok else 'BAD'),flush=True)
        if best is None or sc<best[0]: best=(sc,x,e,ang,cm)
    return best
def save(c,x):
    k=M.PREF[c];P2=json.load(open(M.QF));P2.update({k+'Qx':float(x[0]),k+'Qy':float(x[1]),k+'Gx':float(x[2]),k+'Gy':float(x[3]),k+'L':float(x[4])});json.dump(P2,open(M.QF,'w'),indent=1)
def run_pair(cL,cR,orient,R=28,top=10):
    rowsL=grid(cL,orient,PIN[M.PIVK[cL]] if orient=='A' else [0,0],R);best=None;seen=[]
    def mir(Q):
        if cL=='legL': return np.array([-Q[0],Q[1]])
        d=np.asarray(Q)-PIN['elL_f'];return PIN['elR_f']+np.array([-d[0],d[1]])
    for z in rowsL:
        if any(np.linalg.norm(z[1]-s_)<5 for s_ in seen): continue
        seen.append(z[1])
        if len(seen)>top: break
        QL=z[1];QR=mir(QL)
        if orient=='A':
            W=world(cR,QR);Pl=np.array([tl(hpose(M.HOLD[cR],i),W[i]) for i in range(N)]);GR,LR,_=circ(Pl);x0=np.r_[QL,z[2],z[3],GR,LR]
        else:
            x0=np.r_[QL,z[2],z[3],z[2]*np.array([-1,1]),z[3]]
        def f(x):
            QL,GL,LL=x[:2],x[2:4],x[4];QR=mir(QL);GR=x[5:7];LR=x[7] if orient=='A' else LL
            r=[]
            for c,Q,G,L in ((cL,QL,GL,LL),(cR,QR,GR,LR)):
                a,tr,vi=sim_child(c,Q,G,L);cc,trav=conc_child(c,a,Q,G)
                r+=[err_child(c,a)*M.WT[c],25*np.maximum(0,float(os.environ.get('TMIN','0.40'))-tr),[10*vi],3*cc,rule_child(c,Q,L,a),[1.0*max(0,trav-25)]]
            return np.concatenate([np.ravel(z_) for z_ in r])
        x0=x0[:8] if orient=='A' else x0[:7]
        s=least_squares(f,x0,max_nfev=80);x=s.x;QL,GL,LL=x[:2],x[2:4],x[4];QR=mir(QL);GR=x[5:7];LR=x[7] if orient=='A' else LL
        tot=[];ok=True
        for c,Q,G,L in ((cL,QL,GL,LL),(cR,QR,GR,LR)):
            a,tr,vi=sim_child(c,Q,G,L);cc,trav=conc_child(c,a,Q,G);e=np.linalg.norm(err_child(c,a).reshape(-1,2),axis=1).max();ang=np.abs((a[:,2]-D[c][:,2]+180)%360-180).max()
            ok&=(tr.min()>=0.35 and vi<0.01);tot.append((c,e,ang,tr.min(),cc.max(),trav,Q,G,L))
        sc=max(z_[1] for z_ in tot)+2*max(z_[4] for z_ in tot)+(0 if ok else 50)
        print(' pair',' | '.join('%s err %.2f ang %.2f tmin %.2f conc %.2f trav %.1f'%z_[:6] for z_ in tot),'' if ok else 'BAD',flush=True)
        if best is None or sc<best[0]: best=(sc,tot)
    return best
if __name__=='__main__':
    if mode in ('legs','fists'):
        cL,cR=('legL','legR') if mode=='legs' else ('fistL','fistR');b=run_pair(cL,cR,M.ORIENT[cL])
        print('BEST',[(z[0],round(z[1],2),round(z[2],2),round(z[4],2)) for z in b[1]])
        P2=json.load(open(M.QF))
        for c,e,ang,tm,cm,trav,Q,G,L in b[1]:
            k=M.PREF[c];P2.update({k+'Qx':float(Q[0]),k+'Qy':float(Q[1]),k+'Gx':float(G[0]),k+'Gy':float(G[1]),k+'L':float(L)})
        json.dump({k:v for k,v in P2.items() if k[:2] in ('lL','lR','fL','fR')},open('/home/claude/mech/v5fit_%s.json'%mode,'w'),indent=1)
    if mode in ('head','armL','armR'):
        c=mode;K=PIN[M.PIVK[c]]
        around=K if M.ORIENT[c]=='A' else [0,0]
        b=run_single(c,around,R=M.LEVMAX[c]);print('BEST',c,b[2],b[3],b[4]);json.dump({'x':b[1].tolist(),'err':b[2],'ang':b[3],'conc':b[4]},open('/home/claude/mech/v5fit_%s_%s.json'%(c,M.HOLD[c]+os.environ.get('LEVH','')),'w'))
