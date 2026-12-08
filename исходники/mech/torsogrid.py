import sys;sys.path.insert(0,'/home/claude/mech');from gearfit import *
def job(O):
    best=None
    for dr in (1,-1):
        global fitfix
        x,rms,mx,pen=fitfix_d('torso',O,dr)
        if best is None or rms+5*pen.sum()<best[0]: best=(rms+5*pen.sum(),rms,mx,dr,x)
    return O,best
def fitfix_d(body,O,dr):
    import gearfit
    return gearfit.fitfix(body,O,1,dr,n=10,emax=15)
if __name__=='__main__':
    Os=[(x,y) for x in (20,30,40,50) for y in (-35,-25,-15,-5,5)]
    with mp.Pool(2) as p:
        for O,b in p.imap(job,Os): print('O(%d,%d) dir %+d rms %.2f max %.2f e %.1f L %.1f'%(O[0],O[1],b[3],b[1],b[2],b[4][2],b[4][4]),flush=True)
