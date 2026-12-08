import sys;sys.path.insert(0,'/home/claude/mech');from gearfit import *
def job(a):
    body,ox,oy,k,dr=a;x,rms,mx,pen=fitfix(body,(ox,oy),k,dr,n=25,emax=12)
    np.save('g2_%s_%d_%d_%d_%d.npy'%(body,ox,oy,k,dr),x)
    return '%-7s O(%3.0f,%3.0f) %dx dir%+d: rms %5.2f max %5.2f pen %s | Q(%.1f,%.1f) e %.1f ph %.0f L %.1f'%(body,ox,oy,k,dr,rms,mx,np.round(pen,2),x[0],x[1],x[2],np.degrees(x[3])%360,x[4])
if __name__=='__main__':
    jobs=[]
    for spec in sys.argv[1:]:
        b,ox,oy,k,dr=spec.split(':');jobs.append((b,float(ox),float(oy),int(k),int(dr)))
    with mp.Pool(2) as p:
        for r in p.imap(job,jobs): print(r,flush=True)
