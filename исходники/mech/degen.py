# For body B and frame A: points p on B whose path in A's frame is a back-and-forth curve (pin-in-slot candidates)
import numpy as np
exec(open('/home/claude/mech/load.py').read())
def rel(B,A,p):
    W=world(B,np.asarray(p,float)) if B!='world' else np.tile(p,(N,1))
    return local(A,W) if A!='world' else W
def thick(P):
    # min over reflection time tau of max |P(t)-P(tau-t)| using Fourier interpolation (tau on fine grid)
    Z=P[:,0]+1j*P[:,1];C=np.fft.fft(Z)/N;k=np.fft.fftfreq(N,1/N)
    tt=t
    best=(1e9,0)
    for tau in np.linspace(0,2*np.pi,360,endpoint=False):
        # Z(tau-t)=sum C_k e^{ik(tau-t)}
        Zr=np.array([np.sum(C*np.exp(1j*k*(tau-ti))) for ti in tt])
        d=np.abs(Z-Zr).max()
        if d<best[0]: best=(d,tau)
    return best
def span(P): return np.ptp(P,axis=0).max()
if __name__=='__main__':
    import sys
    for B in D: pass
