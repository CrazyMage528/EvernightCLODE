import numpy as np,json,sys
from scipy.optimize import least_squares
exec(open('/home/claude/mech/load.py').read())
TP=D['torso'].copy()
def T(pose,p): c,s=np.cos(np.radians(pose[2])),np.sin(np.radians(pose[2]));return pose[:2]+np.array([c*p[0]-s*p[1],s*p[0]+c*p[1]])
def Tinv(pose,w): c,s=np.cos(np.radians(pose[2])),np.sin(np.radians(pose[2]));d=w-pose[:2];return np.array([c*d[0]+s*d[1],-s*d[0]+c*d[1]])
MODE=sys.argv[1] if len(sys.argv)>1 else 'rod'
# params: p1(2) c1(2) R1 p2(2) c2(2) R2 | rod: O(2) r ph B(2) L  | bar: a ph p(2) xb0
def unpack(q):
    d=dict(p1=q[0:2],c1=q[2:4],R1=q[4],p2=q[5:7],c2=q[7:9],R2=q[9])
    if MODE=='rod': d.update(O=q[10:12],r=q[12],ph=q[13],B=q[14:16],L=q[16])
    else: d.update(a=q[10],ph=q[11],p=q[12:14],xb0=q[14])
    return d
S_=1
def cons(pose,ti,d):
    g=[np.linalg.norm(T(pose,d['p1'])-d['c1'])-d['R1'],np.linalg.norm(T(pose,d['p2'])-d['c2'])-d['R2']]
    if MODE=='rod':
        C=d['O']+d['r']*np.array([np.cos(ti+d['ph']),S_*np.sin(ti+d['ph'])]);g.append(np.linalg.norm(T(pose,d['B'])-C)-d['L'])
    else:
        g.append(T(pose,d['p'])[0]-(d['xb0']+d['a']*np.cos(ti+d['ph'])))
    return np.array(g)
def simulate(q):
    d=unpack(q);out=np.zeros((N,3));pose=TP[0].copy();bad=0
    for i in range(N):
        pose=TP[i].copy() if i==0 else pose
        for it in range(30):
            g=cons(pose,t[i],d)
            if np.abs(g).max()<1e-6: break
            J=np.zeros((3,3));h=1e-5
            for j in range(3):
                pp=pose.copy();pp[j]+=h;J[:,j]=(cons(pp,t[i],d)-g)/h
            try: dx=np.linalg.solve(J,-g)
            except np.linalg.LinAlgError: bad+=1;break
            dx[2]=np.clip(dx[2],-5,5);dx[:2]=np.clip(dx[:2],-5,5);pose=pose+dx
        if np.abs(cons(pose,t[i],d)).max()>1e-3: bad+=1
        out[i]=pose
    return out,bad
PTS=[np.array(v) for v in ([-12.9,24.5],[-2.4,17.3],[0,-10],[15,40],[-15,40])]
def err(out):
    e=[]
    for p in PTS: e.append(np.array([T(out[i],p)-T(TP[i],p) for i in range(N)]).ravel())
    return np.concatenate(e)
def resid(q):
    d=unpack(q);out,bad=simulate(q);r=[err(out),[30.0*bad]]
    # placement: wall slot centers and pins (world) inside the box/panel zone, crank inside the panel
    zone=lambda P,m=0: [max(0,abs(P[0])-(40-m)),max(0,P[1]-(-12+0)),max(0,-40-P[1])]
    pen=[]
    for k in ('c1','c2'): pen+=zone(d[k])
    for k,c in (('p1','c1'),('p2','c2')):
        W=np.array([T(out[i],d[k]) for i in range(0,N,3)]);pen+=[max(0,W[:,1].max()-(-12)),max(0,-40-W[:,1].min()),max(0,np.abs(W[:,0]).max()-40)]
    if MODE=='rod':
        pen+=zone(d['O'],12);pen+=[max(0,d['r']-12),max(0,3-d['r']),max(0,d['L']-60)]
        W=np.array([T(out[i],d['B']) for i in range(0,N,3)]);pen+=[max(0,W[:,1].max()-(-12)),max(0,-40-W[:,1].min())]
    else:
        pen+=[max(0,d['a']-12)];W=np.array([T(out[i],d['p']) for i in range(0,N,3)]);pen+=[max(0,W[:,1].max()-(-12)),max(0,-40-W[:,1].min())]
    r.append(3*np.array(pen));return np.concatenate(r)
def report(q,tag):
    out,bad=simulate(q);e=err(out).reshape(len(PTS),N,2);dn=np.linalg.norm(e,axis=2)
    ang=out[:,2]-TP[:,2]
    print(tag,'bad',bad,'pt err rms %.2f max %.2f | angle err max %.2f deg'%(np.sqrt((dn**2).mean()),dn.max(),np.abs(ang).max()))
    return dn.max()
if __name__=='__main__':
    rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 0)
    base=[-4,-30,-0.6,-15.8,14.3,-12,-54,-13.2,-43.5,19.8]
    best=None
    for trial in range(int(sys.argv[3]) if len(sys.argv)>3 else 12):
        if MODE=='rod':
            q0=np.r_[base,rng.uniform(-30,30),rng.uniform(-38,-15),rng.uniform(4,11),rng.uniform(0,2*np.pi),rng.uniform(-30,30),rng.uniform(-60,-20),rng.uniform(15,45)]
            for s in (1,-1):
                S_=s
                try: sol=least_squares(resid,q0,max_nfev=150,x_scale=1.0)
                except Exception as ex: continue
                c=np.abs(sol.fun).sum()
                if best is None or sol.cost<best[0]: best=(sol.cost,sol.x,s);print('trial',trial,'s',s,'cost %.1f'%sol.cost,flush=True);report(sol.x,'  ')
        else:
            q0=np.r_[base,rng.uniform(5,12),rng.uniform(0,2*np.pi),rng.uniform(-30,30),rng.uniform(-60,-40),rng.uniform(-10,10)]
            sol=least_squares(resid,q0,max_nfev=150)
            if best is None or sol.cost<best[0]: best=(sol.cost,sol.x,1);print('trial',trial,'cost %.1f'%sol.cost,flush=True);report(sol.x,'  ')
    S_=best[2];sol=least_squares(resid,best[1],max_nfev=600);report(sol.x,'FINAL '+MODE)
    json.dump({'mode':MODE,'s':S_,'q':sol.x.tolist()},open('/home/claude/mech/torso4_%s.json'%MODE,'w'))
    print(unpack(sol.x))
