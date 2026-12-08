import json,subprocess,itertools
Wm=(-13.49,35.0)
H={'H1':[(-9,-6),(27,-9)],'H2':[(-6,-36),(18,-36)],'H3':[(24,-9),(33,-15)],'H4':[(6.5,35),(27,-12)],'H5':[(-6,-6),(21,-36)]}
V={'V1':[(26.6,-13.4),(34.6,-13.4)],'V2':[(24,-9),(36,-18)]}
for (hn,hp),(vn,vp) in itertools.product(H.items(),V.items()):
    json.dump({'d1':[hp[0][0]-Wm[0],hp[0][1]-Wm[1]],'d2':[hp[1][0]-Wm[0],hp[1][1]-Wm[1]]},open('hs2guides.json','w'))
    json.dump(vp,open('vsguides.json','w'))
    subprocess.run('cp bak12/v3z.json v3z.json; bash iter.sh > g_tmp.txt 2>&1; bash iter.sh > g_tmp.txt 2>&1',shell=True)
    t=open('g_tmp.txt').read().splitlines()
    g=lambda s:[l for l in t if l.startswith(s)]
    low=subprocess.run('timeout 300 python3 lowcheck.py',shell=True,capture_output=True,text=True).stdout.strip().splitlines()[-1:]
    print(hn,vn,g('violations'),g('total'),g('back depth'),low,flush=True)
