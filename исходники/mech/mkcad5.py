import sys,json,os;sys.path.insert(0,'/home/claude/mech')
qf,outf=sys.argv[1],sys.argv[2];os.environ['V5Q']=qf
import numpy as np
import v5sim as M
Q=json.load(open(qf));q=np.array([Q[k] for k in M.KEYS]);out,ex=M.simulate(q)
C=json.load(open('/home/claude/work/cad.json'))
def comp(base,off):
    o=out[base];return [[*(o[i,:2]+M.rot(np.radians(o[i,2]))@np.array(off)),float(o[i,2])] for i in range(M.N)]
for b in ('torso','head','armL','armR','fistL','fistR','braidL','legL','legR'): C['drv'][b]=out[b].tolist()
C['drv']['braidRm']=out['braidR'].tolist();C['drv']['headN']=comp('head',(-6.7,-30.54));C['drv']['legLg']=comp('legL',M.LEGOFF)
json.dump(C,open(outf,'w'))
M.report(q,'v5')
