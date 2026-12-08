import sys;sys.path.insert(0,'.');from load import *
def Tm(body):
    d=D[body];return [(d[i,:2],R(d[i,2])) for i in range(N)]
def pin(A,B):
    # find p in A-frame such that world point is fixed in B-frame: minimize var of B^-1(A p)
    TA=Tm(A);TB=Tm(B)
    # q_i = RB^T (tA + RA p - tB) = RB^T RA p + RB^T (tA - tB); want q_i = const c -> unknowns p(2), c(2)
    rows=[];rhs=[]
    for (tA,RA),(tB,RB) in zip(TA,TB):
        M=RB.T@RA;v=RB.T@(tA-tB);rows.append(np.c_[M,-np.eye(2)]);rhs.append(-v)
    Aa=np.vstack(rows);b=np.concatenate(rhs);s,res,rk,sv=np.linalg.lstsq(Aa,b,rcond=None)
    p=s[:2];c=s[2:];q=np.array([RB.T@(tA+RA@p-tB) for (tA,RA),(tB,RB) in zip(TA,TB)])
    err=np.sqrt(((q-c)**2).sum(1).mean());return p,c,err,sv.min()
if __name__=="__main__":
    B=['world','torso','head','armL','armR','fistL','fistR','braidL','legL','legR','sleeveL']
    for i,a in enumerate(B):
        for b in B[i+1:]:
            p,c,err,smin=pin(a,b)
            if err<1.5 and smin>0.05: print(a,b,err,p,c)
