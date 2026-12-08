import sys,json;sys.path.insert(0,'/home/claude/mech');from v3sim import *
from cover import lookup
Q=json.load(open(sys.argv[1] if len(sys.argv)>1 else 'v3q.json'));q=np.array([Q[k] for k in KEYS]);out,ex=simulate(q);T=track(out,ex,Q)
def rep(fld,k,mode):
    sd=np.array([lookup(SDF[fld],i,T[k][i])[0] for i in range(N)]);v=(sd+2) if mode=='in' else (2-sd);return v.max(),int((v>0).sum())
for fld,pts in PTS.items():
    for k in pts: m,c=rep(fld,k,'in');print('IN  %-6s %-4s worst %5.1f frames %d'%(fld,k,m,c)) if m>0 else None
for fld,pts in OUTS.items():
    for k in pts: m,c=rep(fld,k,'out');print('OUT %-6s %-4s worst %5.1f frames %d'%(fld,k,m,c)) if m>0 else None
for fld,pts in INS.items():
    for k in pts: m,c=rep(fld,k,'in');print('IN  %-6s %-4s worst %5.1f frames %d'%(fld,k,m,c)) if m>0 else None
for fld,segs in SEGS.items():
    for a,b in segs:
        worst=0;cnt=0
        for s in (0.2,0.4,0.6,0.8):
            P_=T[a]+(T[b]-T[a])*s;sd=np.array([lookup(SDF[fld],i,P_[i])[0] for i in range(N)]);v=sd+1;worst=max(worst,v.max());cnt+=int((v>0).sum())
        if worst>0: print('SEG %-4s %s-%s worst %5.1f n %d'%(fld,a,b,worst,cnt))
