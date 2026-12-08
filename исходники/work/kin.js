const P={r:12,rB:4,L:30,d:20,a:8.5,b:8.5,hN:56,hS:52,r1:16,s:15.5,t:8,Lr:78.1,aU:29,e:9,rx:0,bA:18,lag:60,q:8};
const UA=35, HEADC=36, HEADR=33, OY=30, GEAR=9, BX=30, BY=15, LB=46; // GEAR: pitch radius of the 18z 2x gear (module 1), main 36z is 2*GEAR; both on the centre line

const rot=(v,t)=>[v[0]*Math.cos(t)-v[1]*Math.sin(t),v[0]*Math.sin(t)+v[1]*Math.cos(t)];
const add=(a,b)=>[a[0]+b[0],a[1]+b[1]],sub=(a,b)=>[a[0]-b[0],a[1]-b[1]],len=v=>Math.hypot(v[0],v[1]),ang=v=>Math.atan2(v[1],v[0]);
function inter(c1,r1,c2,r2,near){const d=len(sub(c2,c1));if(d>r1+r2||d<Math.abs(r1-r2)||d===0)return null;const a=(r1*r1-r2*r2+d*d)/(2*d),h=Math.sqrt(Math.max(0,r1*r1-a*a));const u=[(c2[0]-c1[0])/d,(c2[1]-c1[1])/d];const m=add(c1,[u[0]*a,u[1]*a]);const p1=[m[0]-u[1]*h,m[1]+u[0]*h],p2=[m[0]+u[1]*h,m[1]-u[0]*h];return len(sub(p1,near))<len(sub(p2,near))?p1:p2;}
function newton1(f,x0){let x=x0;for(let i=0;i<40;i++){const y=f(x);if(y===null)return null;if(Math.abs(y)<1e-10)return x;const h=1e-6,y2=f(x+h);if(y2===null)return null;const dy=(y2-y)/h;if(Math.abs(dy)<1e-12)return null;let st=-y/dy;if(Math.abs(st)>0.2)st=Math.sign(st)*0.2;x+=st;}return Math.abs(f(x))<1e-6?x:null;}

// arm proportions fitted to the drawing: upper arm 35 mm raised aU, forearm 16.5 mm up and 41° inward
const FORE=16.5, FORE_IN=41*Math.PI/180;
const fore=sg=>[-sg*FORE*Math.sin(FORE_IN),FORE*Math.cos(FORE_IN)];
const upper=(p,sg)=>{const a=p.aU*Math.PI/180;return [sg*UA*Math.cos(a),UA*Math.sin(a)];};
const tailv=(p,sg)=>{const a=p.aU*Math.PI/180;return [-sg*p.t*Math.cos(a),-p.t*Math.sin(a)];};
// rest length of the elbow rod: torso point R0 -> forearm tail at rest
function elbowRod(p,sg){const S0=[sg*p.s,0],E0=add(S0,upper(p,sg)),R0=[sg*(p.s+p.rx),-p.e],T0=add(E0,[0,-p.e]);return len(sub(T0,R0));}
function geom(p){const FL=[-p.a,-p.d],FR=[p.a,-p.d];const hy=Math.sqrt(Math.max(1,p.L*p.L-(p.b-p.a)**2));const HL0=[-p.b,-p.d+hy],HR0=[p.b,-p.d+hy];const M0=[0,-p.d+hy];
 const O=[0,-p.d-OY];const N0=add(M0,[0,p.hN]);const Sp0=add(add(M0,[p.s,p.hS]),add(tailv(p,1),[p.t,0])),Sm0=add(add(M0,[-p.s,p.hS]),add(tailv(p,-1),[-p.t,0]));
 return {FL,FR,HL0,HR0,M0,O,B:add(O,[0,-GEAR*3]),N0,eB:null,dB:0,Ap:[Sp0[0]-p.t,Sp0[1]-p.Lr],Am:[Sm0[0]+p.t,Sm0[1]-p.Lr]};}
function pelvis(p,G,th,dy){const FL=add(G.FL,[0,dy]),FR=add(G.FR,[0,dy]);const HL=add(FL,rot(sub(G.HL0,G.FL),th));const HR=inter(FR,p.L,HL,2*p.b,add(HL,[2*p.b,0]));if(!HR)return null;const psi=ang(sub(HR,HL));const M=[(HL[0]+HR[0])/2,(HL[1]+HR[1])/2];return {HL,HR,psi,M,w:(lx,ly)=>add(M,rot([lx,ly],psi))};}
function solveAt(p,G,phi,prev){
 const C=add(G.O,[p.r*Math.sin(phi),p.r*Math.cos(phi)]);
 // second crank on a 2:1 gear lifts the feet bar: top at centre, bottom at both extremes
 const dy=p.rB*Math.cos(2*phi);const CB=add(G.B,[p.rB*Math.sin(2*phi),p.rB*Math.cos(2*phi)]);
 const g=th=>{const pv=pelvis(p,G,th,dy);if(!pv)return null;const u=rot([0,1],pv.psi),cm=sub(C,pv.M);return u[0]*cm[1]-u[1]*cm[0];};
 const th=newton1(g,prev?prev.th:0);if(th===null)return null;const pv=pelvis(p,G,th,dy);
 // head: right leg carries an outward lever at the hip; a vertical rod lifts the head arm at the neck
 const N=pv.w(0,p.hN);const FRn=add(G.FR,[0,dy]);const thR=ang(sub(pv.HR,FRn))-ang(sub(G.HR0,G.FR));
 const Pt=add(pv.HR,rot([p.r1,0],thR));const rh=p.b+p.r1;
 const fb=b2=>len(sub(add(N,rot([rh,0],b2)),Pt))-p.hN;const be=newton1(fb,prev?prev.be:0);if(be===null)return null;
 const Qt=add(N,rot([rh,0],be));const head=add(N,rot([0,HEADC],be));
 // braids: rockers on the torso by the cheeks, tails tied by a bar; the bar rides a slot on the braid mast
 const xb=G.eB*Math.sin(phi-G.dB);const Bm=pv.w(-BX,p.hN+BY),Bp=pv.w(BX,p.hN+BY);const bx=(Bm[0]+Bp[0])/2;let gb=0;if(G.eB!==null){const sg2=(bx-xb)/p.q;if(Math.abs(sg2)>=1)return null;gb=Math.asin(sg2);}
 const arm=(sg,A,pa)=>{const S=pv.w(sg*p.s,p.hS);const tv=tailv(p,sg);const f=ga=>len(sub(add(S,rot(tv,ga)),A))-p.Lr;const ga=newton1(f,pa?pa.ga:0);if(ga===null)return null;
  const E=add(S,rot(upper(p,sg),ga));
  // elbow: forearm is a bell-crank pinned at E; its tail is tied to the torso by the elbow rod
  const R=pv.w(sg*(p.s+p.rx),p.hS-p.e);const rl=elbowRod(p,sg);
  const fd=de=>len(sub(add(E,rot([0,-p.e],de)),R))-rl;const de=newton1(fd,pa?pa.de:0);if(de===null)return null;
  const F=add(E,rot(fore(sg),de));const Tl=add(E,rot([0,-p.e],de));
  const elbow=Math.acos(Math.max(-1,Math.min(1,((S[0]-E[0])*(F[0]-E[0])+(S[1]-E[1])*(F[1]-E[1]))/(len(sub(S,E))*len(sub(F,E))))));
  return {S,ga,de,E,F,R,Tl,elbow,T:add(S,rot(tv,ga))};};
 // shoulder rods are anchored on the feet lift, so the bob does not flap the arms
 const Ap=add(G.Ap,[0,dy]),Am=add(G.Am,[0,dy]);
 const ar=arm(1,Ap,prev&&prev.ar),al=arm(-1,Am,prev&&prev.al);if(!ar||!al)return null;ar.A=Ap;al.A=Am;
 return {phi,C,CB,dy,FL:add(G.FL,[0,dy]),FR:add(G.FR,[0,dy]),th,...pv,N,be,head,ar,al,droop:(-ar.ga+al.ga)/2,Pt,Qt,xb,Bm,Bp,bx,gb};}
function cycle(p){const G=geom(p);
 // pass 1: body only, to get the real sideways motion of the braid pivots; then size the braid eccentric
 G.eB=null;let pr=null,xs=0,xc=0;for(let i=0;i<360;i++){const f=i*Math.PI/180;const s=solveAt(p,G,f,pr);if(!s)return null;pr=s;xs+=s.bx*Math.sin(f)/180;xc+=s.bx*Math.cos(f)/180;}
 const Dq=p.q*Math.sin(p.bA*Math.PI/180),lg=p.lag*Math.PI/180,ec=xs-Dq*Math.cos(lg),es=-(xc+Dq*Math.sin(lg));G.eB=Math.hypot(ec,es);G.dB=Math.atan2(es,ec);
 const out=[];let prev=null;for(let i=0;i<=360;i++){const s=solveAt(p,G,i*Math.PI/180,prev);if(!s)return null;out.push(s);prev=s;}return {G,c:out};}
