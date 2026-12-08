import sys;sys.path.insert(0,'/home/claude/mech');from onedof import *
jobs=[('armL','torso',[-2.4,17.3],['head','legL','legR','ROCK']),('armR','torso',[-9.3,15.6],['head','legL','legR','ROCK']),
      ('fistL','armL',[40.8,0],['torso','head','world','HS','VS']),('fistR','armR',[46.1,0],['torso','head','world','HS','VS'])]
sel=sys.argv[1:] if len(sys.argv)>1 else None
for body,parent,pp,mems in jobs:
    if sel and body not in sel: continue
    for mem in mems:
        x,rms,mx,pen=fit(body,parent,pp,mem,n=25)
        print('%s on %s, link to %s: rms %.2f max %.2f | Q(%.1f,%.1f) G(%.1f,%.1f) L %.1f pen %s'%(body,parent,mem,rms,mx,x[0],x[1],x[2],x[3],x[4],np.round(pen,2)),flush=True)
