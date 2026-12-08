import sys,json,os;sys.path.insert(0,'/home/claude/mech')
var,qf,outf=sys.argv[1],sys.argv[2],sys.argv[3]
os.environ['VARIANT']=var
from v3sim import *
Q=json.load(open(qf));q=np.array([Q.get(k,P0[k]) for k in KEYS]);out,ex=simulate(q)
C=json.load(open('/home/claude/work/cad.json'))
def comp(base,off):
    o=out[base];return [[*(o[i,:2]+rot(np.radians(o[i,2]))@np.array(off)),float(o[i,2])] for i in range(N)]
for b in ('torso','head','armL','armR','fistL','fistR','braidL','legL','legR'): C['drv'][b]=out[b].tolist()
C['drv']['braidRm']=out['braidR'].tolist();C['drv']['headN']=comp('head',(-6.7,-30.54));C['drv']['legLg']=comp('legL',(1.56,0.2))
json.dump(C,open(outf,'w'))
r,rep=errors(out,ex,q);print(var,'  '.join('%s %.2f/%.2f'%(k,*v) for k,v in rep.items() if k in ('torso','head','fistL','fistR','braidL','braidR')))
