import sys;sys.path.insert(0,'/home/claude/mech');from cfit2 import *
def region(body,cons,box,step=0.5):
    x0,y0,x1,y1=box;xs,ys=np.meshgrid(np.arange(x0,x1,step),np.arange(y0,y1,step));X=xs.ravel();Y=ys.ravel();ok=np.ones(len(X),bool)
    for i in range(N):
        d=D[body][i];c,s=np.cos(np.radians(d[2])),np.sin(np.radians(d[2]));P=np.c_[d[0]+c*X-s*Y,d[1]+s*X+c*Y]
        for fld,mode,m in cons:
            sd=lookup(SD[fld],i,P);ok&=(sd<=-m) if mode=='in' else (sd>=m)
    return X[ok],Y[ok]
if __name__=='__main__':
    for b,c in (('fistR',[('HEAD','out',2.0),('FISTR','in',2.0)]),('fistL',[('HEAD','out',2.0),('FISTL','in',2.0)])):
        X,Y=region(b,c,(-40,-40,30,30));print(b,len(X),(X.min(),X.max(),Y.min(),Y.max()) if len(X) else '')
        np.save('qreg_%s.npy'%b,np.c_[X,Y])
