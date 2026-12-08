import numpy as np
def circ(P):  # algebraic circle fit; returns center, r, rms residual
    x,y=P[:,0],P[:,1];A=np.c_[2*x,2*y,np.ones(len(x))];b=x*x+y*y
    s=np.linalg.lstsq(A,b,rcond=None)[0];c=s[:2];r=np.sqrt(s[2]+c@c);res=np.sqrt(np.mean((np.linalg.norm(P-c,axis=1)-r)**2));return c,r,res
def line(P):
    m=P.mean(0);U,S,Vt=np.linalg.svd(P-m);d=Vt[0];res=np.sqrt(np.mean(((P-m)@Vt[1])**2));return m,d,res,S[0]/np.sqrt(len(P))
