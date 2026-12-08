import json,numpy as np
C=json.load(open('/home/claude/work/cad.json'));D={k:np.array(v,float) for k,v in C['drv'].items()}
N=54;t=np.arange(N)/N*2*np.pi
def R(a): a=np.radians(a);c,s=np.cos(a),np.sin(a);return np.array([[c,-s],[s,c]])
def world(body,p):   # body-frame point (mm) -> world trajectory (N,2)
    d=D[body];return np.array([d[i,:2]+R(d[i,2])@p for i in range(N)])
def local(body,P):   # world traj (N,2) -> body-frame (N,2)
    d=D[body];return np.array([R(-d[i,2])@(P[i]-d[i,:2]) for i in range(N)])
def harm(x,k=4):
    F=np.fft.rfft(x)/len(x)*2;return [(abs(F[j]),np.degrees(np.angle(F[j]))) for j in range(1,k+1)]
