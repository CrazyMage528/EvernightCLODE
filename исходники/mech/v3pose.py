import sys,json;sys.path.insert(0,'/home/claude/mech');from v3sim import *
Q=json.load(open('v3q.json'));q=np.array([Q[k] for k in KEYS]);out,ex=simulate(q);p=Q
GP=np.array([18.,5.]);GPOS['GP']=GP;GDIR['GP']=1
def crank2(e,ph,i): return GP+e*np.array([np.cos(2*t[i]+ph),np.sin(2*t[i]+ph)])
POSE={b:out[b].copy() for b in out}
POSE['car']=np.c_[ex['P'],np.zeros(N)];POSE['vs']=np.c_[np.zeros(N),ex['P'][:,1],np.zeros(N)];POSE['hs2']=np.c_[ex['W'],np.zeros(N)]
Wr=np.array([p['rWx'],p['rWy']]);POSE['rock']=np.c_[np.tile(Wr,(N,1)),np.degrees(ex['psi'])]
POSE['GL']=np.c_[np.tile(GL,(N,1)),np.degrees(t)];POSE['GR']=np.c_[np.tile(GR,(N,1)),-np.degrees(t)];POSE['GP']=np.c_[np.tile(GP,(N,1)),np.degrees(2*t)]
def W2(b,pt,i=None):
    P=POSE[b];pt=np.asarray(pt,float)
    if i is None: return np.array([P[j,:2]+rot(np.radians(P[j,2]))@pt for j in range(N)])
    return P[i,:2]+rot(np.radians(P[i,2]))@pt
def L2(b,Pw):  # world traj -> body frame traj
    P=POSE[b];return np.array([rot(-np.radians(P[j,2]))@(Pw[j]-P[j,:2]) for j in range(N)])
# world trajectories of driving pins
CR={}
CR['car']=np.array([crank('GL',p['A1'],p['f1'],i) for i in range(N)])
CR['hs2']=np.array([crank('GR',p['A3'],p['f3'],i) for i in range(N)])
CR['vs']=np.array([crank2(p['A2'],p['f2']+np.pi/2,i) for i in range(N)])
CR['armL']=np.array([crank('GR',p['aLe'],p['aLph'],i) for i in range(N)])
CR['armR']=np.array([crank('GL',p['aRe'],p['aRph'],i) for i in range(N)])
CR['fistL']=np.array([crank('GL',p['fLe'],p['fLph'],i) for i in range(N)])
CR['rock']=np.array([crank('GR',p['kE'],p['kPh'],i) for i in range(N)])
if __name__=='__main__':
    # sanity: yoke offsets constant?
    for b,ax in (('car',0),('hs2',0),('vs',1)):
        d=POSE[b][:,ax]-CR[b][:,ax];print(b,'offset',d.mean().round(2),'spread',np.ptp(d).round(3))
    pts={'P':ex['P'],'W':ex['W'],'headpiv':W2('torso',PIN['head_t']),'armLpiv':W2('torso',PIN['armL_t']),'armRpiv':W2('torso',PIN['armR_t']),
         'elbowL':W2('armL',PIN['elL_a']),'elbowR':W2('armR',PIN['elR_a']),'hG':W2('car',[p['hGx'],p['hGy']]),'hQ':W2('head',[p['hQx'],p['hQy']]),
         'aLQ':W2('armL',[p['aLQx'],p['aLQy']]),'aRQ':W2('armR',[p['aRQx'],p['aRQy']]),'fLQ':W2('fistL',[p['fLQx'],p['fLQy']]),'fRQ':W2('fistR',[p['fRQx'],p['fRQy']]),'fRG':W2('head',[p['fRGx'],p['fRGy']]),
         'lLQ':W2('legL',[p['lLQx'],p['lLQy']]),'lLG':W2('torso',[p['lLGx'],p['lLGy']]),'lRQ':W2('legR',[p['lRQx'],p['lRQy']]),'lRG':W2('torso',[p['lRGx'],p['lRGy']]),
         'brLpiv':W2('head',PIN['brL_h']),'brRpiv':W2('head',PIN['brR_h']),'bLQ':W2('braidL',[p['bLQx'],p['bLQy']]),'bRQ':W2('braidR',[p['bRQx'],p['bRQy']]),
         'bLG':W2('rock',[p['bLGx'],p['bLGy']]),'bRG':W2('rock',[p['bRGx'],p['bRGy']]),'kU':W2('rock',[p['kUx'],p['kUy']])}
    for k,v in pts.items(): print('%-8s x %6.1f..%6.1f  y %6.1f..%6.1f'%(k,v[:,0].min(),v[:,0].max(),v[:,1].min(),v[:,1].max()))
    json.dump({k:v.tolist() for k,v in pts.items()},open('v3pts.json','w'))
