import sys,json;sys.path.insert(0,'/home/claude/mech')
from v3parts import *
Z=json.load(open('/home/claude/mech/v3z.json'))
low=[];out=[]
for k,pt in PARTS.items():
    P,C=pt.poly();S=P.difference(C)
    ys=min(pt.world(i,S).bounds[1] for i in range(0,N,2))
    if ys<-41.5: low.append('%s %.1f'%(k,ys))
print('LOW:',low)
