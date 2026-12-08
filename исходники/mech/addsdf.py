import sys;sys.path.insert(0,'/home/claude/mech')
from cover2 import *
Z=dict(np.load('sdf.npz'))
NEW={'MID':['накладка','p_платье_wb','линза','g_голова','g_рука_Л','g_рука_П','g_воротник','box'],'NAKL':['накладка']}
for k,v in NEW.items():
    M=masks(v);Z[k]=np.array([sdf(M[i]) for i in range(N)]);print(k,flush=True)
np.savez_compressed('sdf.npz',**Z)
