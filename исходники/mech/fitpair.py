import sys,json,numpy as np,os
os.environ['SYM']='1'
from scipy.optimize import least_squares
import v4sim as M
from load import D,N,t,world
rot=M.rot;PIN=M.PIN
q=np.array([M.P0[k] for k in M.KEYS]);OUT,EX=M.simulate(q)
def tw(pose,pt): return pose[:2]+rot(np.radians(pose[2]))@np.asarray(pt)
def tl(pose,w): return rot(-np.radians(pose[2]))@(np.asarray(w)-pose[:2])
def hpose(h,i):
    if h=='rock': return np.r_[EX['R0'],np.degrees(EX['psi'][i])]
    if h=='bar': return np.r_[EX['P'][i][0],0,0]
    return D[h][i]
PAIR={'arm':dict(c=('armL','armR'),h='bar',par=('torso','torso'),pp=('armL_t','armR_t'),pc=('armL_a','armR_a')),
      'fist':dict(c=('fistL','fistR'),h='head',par=('armL','armR'),pp=('E','E'),pc=('elL_f','elR_f')),
      'leg':dict(c=('legL','legR'),h='torso',par=('world','world'),pp=('legL_w','legR_w'),pc=('legL_b','legR_b')),
      'braid':dict(c=('braidL','braidR'),h='rock',par=('head','head'),pp=('brL_h','brR_h'),pc=('brL_b','brR_b'))}
def mir(pair,QL):
    if pair=='arm': return np.array([QL[0],-QL[1]])
    if pair=='leg': return np.array([-QL[0],QL[1]])
    a,b={'fist':('elL_f','elR_f'),'braid':('brL_b','brR_b')}[pair];d=QL-PIN[a];return PIN[b]+np.array([-d[0],d[1]])
def sim(pair,x):
    S=PAIR[pair];QL=x[:2];QR=mir(pair,QL);E=x[8] if pair=='fist' else None;res=[];M.V.TR.clear();M.V.VIOL[0]=0
    for j,(c,Qb,G,L) in enumerate(((S['c'][0],QL,x[2:4],x[4]),(S['c'][1],QR,x[5:7],x[7]))):
        a=np.zeros(N)
        for i in range(N):
            pp=np.array([E,0.0]) if S['pp'][j]=='E' else PIN[S['pp'][j]]
            par=S['par'][j];piv=pp if par=='world' else tw(D[par][i],pp)
            pose,_=M.solve_link(piv,PIN[S['pc'][j]],Qb,tw(hpose(S['h'],i),G),L,world(c,Qb)[i]);a[i]=pose[2]
        res.append((a-D[c][:,2]+180)%360-180)
        if pair=='fist':   # also the fist position (elbow moves with E)
            pv=np.array([tw(D[S['par'][j]][i],[E,0.0]) for i in range(N)]);ref=world(S['par'][j],PIN['elL_a' if j==0 else 'elR_a'])
            res.append(1.5*np.linalg.norm(pv-ref,axis=1))
    return res,np.array(M.V.TR),M.V.VIOL[0]
def fitpair(pair,top=int(os.environ.get('TOP','15'))):
    S=PAIR[pair];K=PIN[S['pc'][0]];rows=[]
    for dx in np.arange(-40,41,3.0):
        for dy in np.arange(-40,41,3.0):
            QL=K+np.array([dx,dy]);r=np.hypot(dx,dy)
            if r<8 or r>40: continue
            QR=mir(pair,QL);sc=0;GL=[]
            for c,Qb in ((S['c'][0],QL),(S['c'][1],QR)):
                W=world(c,Qb);Pl=np.array([tl(hpose(S['h'],i),W[i]) for i in range(N)])
                x_,y_=Pl[:,0],Pl[:,1];A=np.c_[2*x_,2*y_,np.ones(N)];s=np.linalg.lstsq(A,x_*x_+y_*y_,rcond=None)[0];G=s[:2];L=np.sqrt(max(s[2]+G@G,1e-6))
                if L>110: m=Pl.mean(0);u,sv,vt=np.linalg.svd(Pl-m);G=m+vt[1]*110;L=110.0
                sc=max(sc,np.abs(np.linalg.norm(Pl-G,axis=1)-L).max()/r);GL+=[G,L]
            rows.append((sc,QL,GL))
    rows.sort(key=lambda z:z[0]);best=None
    for z in rows[:top]:
        x0=np.r_[z[1],z[2][0],z[2][1],z[2][2],z[2][3]]
        if pair=='fist': x0=np.r_[x0,43.45]
        def f(x):
            r,tr,vi=sim(pair,x);return np.r_[np.concatenate(r),(5*max(0,38-x[8])+5*max(0,x[8]-49)) if pair=='fist' else 0,15*np.maximum(0,0.42-tr),10*vi,2*max(0,8-x[4]),2*max(0,8-x[7]),0.5*max(0,x[4]-110),0.5*max(0,x[7]-110),3*max(0,np.linalg.norm(x[:2]-K)-40)]
        try: sol=least_squares(f,x0,max_nfev=80)
        except Exception: continue
        r,tr,vi=sim(pair,sol.x);e=max(np.abs(r[0]).max(),np.abs(r[1]).max())+(0 if pair!='fist' else 0)
        print('   cand err %.2f tmin %.2f viol %.2f Q %s'%(e,tr.min(),vi,np.round(sol.x[:2],1)),flush=True)
        if tr.min()<float(os.environ.get('TMIN','0.38')) or vi>0.01: continue
        if best is None or e<best[0]: best=(e,sol.x,tr.min());print(pair,'err %.2f (L %.2f R %.2f) tmin %.2f'%(e,np.abs(r[0]).max(),np.abs(r[1]).max(),tr.min()),np.round(sol.x,1).tolist(),flush=True)
    return best
if __name__=='__main__':
    pair=sys.argv[1];b=fitpair(pair)
    if b: json.dump({'err':b[0],'x':b[1].tolist()},open('/home/claude/mech/fitpair_%s.json'%pair,'w'))
