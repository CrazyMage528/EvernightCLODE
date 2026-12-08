import sys;sys.path.insert(0,'/home/claude/mech')
import numpy as np,v4sim as M
q=np.array([M.P0[k] for k in M.KEYS]);p=M.mirror_pairs(dict(zip(M.KEYS,q)));out,ex=M.simulate(q);M.conceal(out,ex,p)
tw=M.to_world;rot=M.rot;N=M.N
for c,k in M.PREF.items():
    h=M.HOLD[c];o=M.ORIENT[c];Qb=[p[k+'Qx'],p[k+'Qy']];Gb=[p[k+'Gx'],p[k+'Gy']]
    Qw=np.array([tw(out[c][i],Qb) for i in range(N)]);hp=[M.frame_pose(h,out,ex,i) for i in range(N)];Gw=np.array([tw(hp[i],Gb) for i in range(N)])
    cc=M.CHILDC[c];hc=M.HOLDC[h]
    if o=='A':
        pin=Qw;pg=cc;Pl=np.array([rot(-np.radians(hp[i][2]))@(Qw[i]-hp[i][:2]) for i in range(N)]);fr=hp;sg=hc
    else:
        pin=Gw;pg=hc;Pl=np.array([rot(-np.radians(out[c][i][2]))@(Gw[i]-out[c][i][:2]) for i in range(N)]);fr=list(out[c]);sg=cc
    ps=np.array([M.sd4(pg,i,pin[i])[0] for i in range(N)])
    ss=np.array([M.sd4(sg,i,np.array([tw(fr[i],s) for s in Pl[::3]])).max() for i in range(N)])
    print('%-7s %s holder %-5s pin %+5.1f  slot %+5.1f   (need <= -%.1f)'%(c,o,h,ps.max(),ss.max(),M.MSLOT))
R0=ex['R0'];w=[]
for i in range(N):
    for s in (0.33,0.66): w.append((M.sd4('ALL',i,np.array([R0+(ex['K3'][i]-R0)*s]))[0],'rocker->K3'))
    P=ex['P'][i];W=ex['W'][i]
    for s in (0.25,0.5,0.75): w.append((M.sd4('TORSO',i,np.array([P+(W-P)*s]))[0],'spine'))
print('bars worst',max(w))
