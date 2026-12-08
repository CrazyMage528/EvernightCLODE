import numpy as np,itertools
exec(open('/home/claude/mech/compact1.py').read().split("xs=np.arange")[0])
import v3sim as S
PIV={'head':('torso',S.PIN['head_t']),'armL':('torso',S.PIN['armL_t']),'armR':('torso',S.PIN['armR_t']),
     'fistL':('armL',S.PIN['elL_a']),'fistR':('armR',S.PIN['elR_a']),'braidL':('head',S.PIN['brL_h']),'braidR':('head',S.PIN['brR_h']),
     'legL':('world',S.PIN['legL_w']),'legR':('world',S.PIN['legR_w'])}
def frame_path(C,p,Sf):
    W=world(C,np.asarray(p,float));return W if Sf=='world' else local(Sf,W)
def pivot_in_child(C):
    Pa,k=PIV[C];Wk=world(Pa,k) if Pa!='world' else np.tile(k,(N,1));return local(C,Wk).mean(0)
out={}
for C in PIV:
    Pa,_=PIV[C];K=pivot_in_child(C)
    cands=[s for s in ('world','torso','head','armL','armR') if s not in (Pa,C)]
    rows=[]
    for Sf in cands:
        for dx in np.arange(-50,51,2.5):
            for dy in np.arange(-50,51,2.5):
                p=K+np.array([dx,dy]);r=np.hypot(dx,dy)
                if r<8: continue
                Pp=frame_path(C,p,Sf);(cr,c,Rr),(lr,m,d)=circfit(Pp)
                res=cr if Rr<150 else lr
                rows.append((res/r*57.3,res,Sf,p.round(1),Rr,c.round(1),np.ptp(Pp,0).max()))
    rows.sort(key=lambda z:z[0])
    out[C]=rows
    print('%s (pivot on %s at %s):'%(C,Pa,K.round(1)))
    seen=set()
    for z in rows:
        if z[2] in seen: continue
        seen.add(z[2]);print('   in %-6s slot: ~%.1f deg err (res %.2f mm) pin %s R %.0f center %s travel %.0f'%(z[2],z[0],z[1],z[3],z[4],z[5],z[6]))
