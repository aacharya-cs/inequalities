"""Original numeric checks (sampling) for the examples, exercises and problems, plus the Appendix A summary sheet.
Every line prints OK or FAIL; the script exits non-zero if any check fails."""
import numpy as np, math, sys
rng=np.random.default_rng(1)
N=400000
def pos(n=3):
    # mixture: wide log-uniform + near-equal + near-zero
    X=np.exp(rng.uniform(-4,4,(N,n)))
    X[:N//4]=1+0.05*rng.standard_normal((N//4,n)); X=np.abs(X)+1e-9
    X[N//4:N//2,0]*=1e-3
    return X
results=[]; fails=[]
def chk(name,f,X,tol=1e-9):
    v=f(*X.T); m=np.nanmin(v); results.append((name,m)); 
    flag="OK " if m>=-tol*max(1,np.nanmax(np.abs(v))*1e-6) else "FAIL"
    print(f"{flag} {name:40s} min={m:.3e}")
    if flag=="FAIL": fails.append(name)
def near(name,got,want,tol=1e-4):
    good=abs(got-want)<=tol*max(1,abs(want)); print(("OK " if good else "FAIL"),f"{name:40s} got={got:.8g} want={want:.8g}")
    if not good: fails.append(name)
def norm_sum(X,s):  return X*(s/X.sum(1,keepdims=True))
def norm_prod(X):   return X/np.prod(X,1,keepdims=True)**(1/X.shape[1])
P=pos(); a,b,c=P.T
# ---- Ch1
chk("E1.1",lambda a,b,c:(a+b)*(b+c)*(c+a)/(8*a*b*c)-1,P)
chk("E1.2",lambda a,b,c:a/b+b/c+c/a-3,P)
x=np.exp(rng.uniform(-5,5,N)); near("E1.3 min x^2+2/x = 3",np.min(x**2+2/x),3)
chk("E1.4",lambda a,b,c:(1/a-1)*(1/b-1)*(1/c-1)-8,norm_sum(P,1))
chk("E1.5",lambda a,b,c:(a**3+b**3+c**3-a*a*b-b*b*c-c*c*a)/(a**3+b**3+c**3),P)
chk("E1.6",lambda a,b,c:a*a+b*b+c*c-a-b-c,norm_prod(P))
for n in range(1,200): assert (1+1/n)**n<(1+1/(n+1))**(n+1)
t=rng.uniform(1e-6,1-1e-6,N); near("E1.8 min = 25/4",np.min((t+1/t)*((1-t)+1/(1-t))),25/4)
chk("E1.9",lambda a,b,c:1/a+1/b+1/c-9,norm_sum(P,1))
chk("E1.11",lambda a,b,c:a/(b+2*c)+b/(c+2*a)+c/(a+2*b)-1,P)
chk("E1.12",lambda a,b,c:(a*a/b+b*b/c+c*c/a)/(a+b+c)-1,P)
chk("E1.13",lambda a,b,c:(a**3/(b+c)+b**3/(c+a)+c**3/(a+b))/(a*a+b*b+c*c)-0.5,P)
u=rng.standard_normal((N,3)); u/=np.linalg.norm(u,axis=1,keepdims=True); near("E1.14 max = 13",np.max(u@np.array([3,4,12])),13)
chk("E1.16",lambda a,b,c:a*np.log(a)+b*np.log(b)+c*np.log(c)-(a+b+c)/3*np.log(a*b*c),P)
chk("E1.17",lambda a,b,c:a*a/(b+c)+b*b/(c+a)+c*c/(a+b)-1.5,norm_sum(P,3))
chk("E1.19",lambda a,b,c:((a*a+b*b)/(2*c)+(b*b+c*c)/(2*a)+(c*c+a*a)/(2*b))/(a+b+c)-1,P)
chk("E1.21",lambda a,b,c:np.sqrt(a*a+1/a**2)+np.sqrt(b*b+1/b**2)+np.sqrt(c*c+1/c**2)-math.sqrt(82),norm_sum(P,1))
chk("E1.22",lambda a,b,c:a/np.sqrt(b+c)+b/np.sqrt(c+a)+c/np.sqrt(a+b)-3/math.sqrt(2),norm_sum(P,3))
chk("IMO01",lambda a,b,c:a/np.sqrt(a*a+8*b*c)+b/np.sqrt(b*b+8*c*a)+c/np.sqrt(c*c+8*a*b)-1,P)
chk("IMO95",lambda a,b,c:1/(a**3*(b+c))+1/(b**3*(c+a))+1/(c**3*(a+b))-1.5,norm_prod(P))
chk("E1.24",lambda a,b,c:(a+1/a)**2+(b+1/b)**2+(c+1/c)**2-100/3,norm_sum(P,1))
chk("E1.27",lambda a,b,c:a*np.log(a)+b*np.log(b)+c*np.log(c),norm_sum(P,3))
chk("pq>=9r ex",lambda a,b,c:((a+b)*(b+c)*(c+a))/((a+b+c)*(a*b+b*c+c*a))-8/9,P)
chk("E1.30",lambda a,b,c:(a**3+b**3+c**3+6*a*b*c)/(a+b+c)**3-0.25,P)
# ---- Ch2
chk("ex amgm-constraint",lambda a,b,c:(1+a)*(1+b)*(1+c)-8*(1-a)*(1-b)*(1-c),norm_sum(P,1))
for n in range(1,500):
    pr=np.prod([(2*k-1)/(2*k) for k in range(1,n+1)]); assert pr<=1/math.sqrt(3*n+1)+1e-15
    assert sum(1/math.sqrt(k) for k in range(1,n+1))>2*(math.sqrt(n+1)-1)
    assert sum(1/k**2 for k in range(1,n+1))<=2-1/n+1e-12
chk("APMO04",lambda a,b,c:(a*a+2)*(b*b+2)*(c*c+2)/(3*(a+b+c)**2)-1,P)
chk("E2.5",lambda a,b,c:(a+b)*(b+c)*(c+a)-4*(a+b+c-1),norm_prod(P))
chk("E2.6",lambda a,b,c:(a**3+b**3+c**3)/(a*b*c)+54*a*b*c/(a+b+c)**3-5,P)
chk("TLT1",lambda a,b,c:1/(1+a*a)+1/(1+b*b)+1/(1+c*c)-1.5,norm_sum(P,3))
chk("USAMO03",lambda a,b,c:8-sum((2*x+y+z)**2/(2*x*x+(y+z)**2) for x,y,z in [(a,b,c),(b,c,a),(c,a,b)]),P)
chk("E2.8",lambda a,b,c:0.9-(a/(1+a*a)+b/(1+b*b)+c/(1+c*c)),norm_sum(P,1))
chk("Japan97",lambda a,b,c:sum((y+z-x)**2/(x*x+(y+z)**2) for x,y,z in [(a,b,c),(b,c,a),(c,a,b)])-0.6,P)
# trig subs
T=pos(); 
def from_tan_half(T):
    A=T/T.sum(1,keepdims=True)*math.pi; return np.tan(A/2)
X=from_tan_half(T); near("tan-half sub gives xy+yz+zx=1",np.max(np.abs(X[:,0]*X[:,1]+X[:,1]*X[:,2]+X[:,2]*X[:,0]-1)),0,1e-9)
chk("E2.10",lambda x,y,z:3*math.sqrt(3)/4-(x/(1+x*x)+y/(1+y*y)+z/(1+z*z)),X)
# acute triangles
A=rng.uniform(0,math.pi/2,(N,2)); A=A[A.sum(1)>math.pi/2]; C=math.pi-A.sum(1); Ang=np.column_stack([A,C])
cs=np.cos(Ang); near("cos sub gives x2+y2+z2+2xyz=1",np.max(np.abs((cs**2).sum(1)+2*cs.prod(1)-1)),0,1e-9)
chk("E2.11",lambda x,y,z:1.5-(x+y+z),cs)
tn=np.tan(Ang); chk("Korea98",lambda x,y,z:1.5-(1/np.sqrt(1+x*x)+1/np.sqrt(1+y*y)+1/np.sqrt(1+z*z)),tn)
chk("E1.26 tan",lambda x,y,z:x+y+z-3*math.sqrt(3),tn)
chk("E2.22 sin>2",lambda A,B,C:np.sin(A)+np.sin(B)+np.sin(C)-2,Ang)
R2=rng.uniform(-10,10,(N,2)); chk("E2.13",lambda x,y:x*x+x*y+y*y-3*(x+y-1),R2)
# triangles (Ravi)
Q=pos(); TRI=np.column_stack([Q[:,1]+Q[:,2],Q[:,2]+Q[:,0],Q[:,0]+Q[:,1]])
chk("IMO83",lambda a,b,c:(a*a*b*(a-b)+b*b*c*(b-c)+c*c*a*(c-a))/(a+b+c)**4,TRI)
chk("E2.16",lambda a,b,c:a/(b+c-a)+b/(c+a-b)+c/(a+b-c)-3,TRI)
chk("Padoa",lambda a,b,c:a*b*c-(a+b-c)*(b+c-a)*(c+a-b),TRI)
chk("Stol ex",lambda a,b,c:(2*(a+b+c)*(a*a+b*b+c*c)-3*(a**3+b**3+c**3+3*a*b*c))/(a+b+c)**3,TRI)
chk("IMO64",lambda a,b,c:(3*a*b*c-(a*a*(b+c-a)+b*b*(c+a-b)+c*c*(a+b-c)))/(a+b+c)**3,TRI)
chk("E2.30",lambda a,b,c:(a**3+b**3+c**3+5*a*b*c-(a*a*(b+c)+b*b*(c+a)+c*c*(a+b)))/(a+b+c)**3,P)
chk("Schur ex",lambda a,b,c:9+3*a*b*c-4*(a*b+b*c+c*a),norm_sum(P,3))
chk("China05",lambda a,b,c:6*(a**3+b**3+c**3)+1-5*(a*a+b*b+c*c),norm_sum(P,1))
chk("E2.20",lambda a,b,c:(a*a+b*b+c*c+2*a*b*c+1-2*(a*b+b*c+c*a)),P*np.array([1,1,1])/np.maximum(1,P.max(1,keepdims=True)/5))
chk("Karamata 1/x",lambda a,b,c:1/a+1/b+1/c-2/(a+b)-2/(b+c)-2/(c+a),P)
chk("Muir ex",lambda a,b,c:(a**5+b**5+c**5-a*b*c*(a*a+b*b+c*c))/(a+b+c)**5,P)
chk("E2.24",lambda a,b,c:a**3+b**3+c**3-(a*b+b*c+c*a),norm_prod(P))
chk("IMO84 R",lambda a,b,c:7/27-(a*b+b*c+c*a-2*a*b*c),norm_sum(P,1))
chk("IMO84 L",lambda a,b,c:(a*b+b*c+c*a-2*a*b*c),norm_sum(P,1))
chk("abc=1 ex",lambda a,b,c:1-(1/(a+b+1)+1/(b+c+1)+1/(c+a+1)),norm_prod(P))
chk("E2.26",lambda a,b,c:a*a+b*b+c*c+9*a*b*c-2*(a*b+b*c+c*a),norm_sum(P,1))
chk("ISL96",lambda a,b,c:1-sum(x*y/(x**5+y**5+x*y) for x,y in [(a,b),(b,c),(c,a)]),norm_prod(P))
chk("E2.28",lambda a,b,c:(a**3+b**3+c**3)/3-((a*a+b*b+c*c)/3)**1.5,P)
chk("uvw ex",lambda a,b,c:a*a+b*b+c*c+a*b*c-4,norm_sum(P,3))
chk("E2.32b",lambda a,b,c:4-(a*a*b+b*b*c+c*c*a+a*b*c),norm_sum(P,3))
chk("E2.4",lambda a,b,c:(a**4+b**4+c**4-a*b*c*(a+b+c))/(a+b+c)**4,P)
# ---- Ch3 triangles
a,b,c=TRI.T; s=(a+b+c)/2; x,y,z=s-a,s-b,s-c
D=np.sqrt(s*x*y*z); r=D/s; R=a*b*c/(4*D)
def ok(name,v):
    m=np.min(v); print(("OK " if m>=-1e-9 else "FAIL"),f"{name:40s} min={m:.3e}")
    if m<-1e-9: fails.append(name)
ok("id xy+yz+zx",-np.abs((x*y+y*z+z*x)-(r*r+4*R*r))/(s*s)+1e-9)
ok("id ab+bc+ca",-np.abs(a*b+b*c+c*a-(s*s+r*r+4*R*r))/(s*s)+1e-9)
Aa=np.arccos(np.clip((b*b+c*c-a*a)/(2*b*c),-1,1)); Bb=np.arccos(np.clip((c*c+a*a-b*b)/(2*c*a),-1,1)); Cc=math.pi-Aa-Bb
ok("id cos sum",-np.abs(np.cos(Aa)+np.cos(Bb)+np.cos(Cc)-1-r/R)+1e-7)
ok("Euler",R/r-2)
ok("Hadwiger-Finsler",(a*a+b*b+c*c-4*math.sqrt(3)*D-(a-b)**2-(b-c)**2-(c-a)**2)/(s*s))
ok("Gerretsen L",(s*s-(16*R*r-5*r*r))/(R*R))
ok("Gerretsen R",(4*R*R+4*R*r+3*r*r-s*s)/(R*R))
ok("s>=3sqrt3 r",s/r-3*math.sqrt(3)); ok("s<=3sqrt3/2 R",1.5*math.sqrt(3)-s/R)
ok("h sum>=9r",(2*D/a+2*D/b+2*D/c)/r-9)
ok("9R2>=sum a2",(9*R*R-(a*a+b*b+c*c))/(R*R))
ok("cos prod<=1/8",0.125-np.cos(Aa)*np.cos(Bb)*np.cos(Cc))
ok("E3.3 ra",(D/x+D/y+D/z)/r-9)
ok("E3.6 upper",(4*(R+r)**2-(a*b+b*c+c*a))/(R*R))
ok("E3.6 lower",(a*b+b*c+c*a-4*math.sqrt(3)*D)/(s*s))
ok("E3.7",math.sqrt(3)/(2*r)*r-(1/a+1/b+1/c)*r)
ok("m_a<(b+c)/2",(b+c)/2-np.sqrt(2*b*b+2*c*c-a*a)/2)
ok("sum a cosA = 2D/R",-np.abs(a*np.cos(Aa)+b*np.cos(Bb)+c*np.cos(Cc)-2*D/R)/s+1e-9)
ok("P3 <2",2-(a/(b+c)+b/(c+a)+c/(a+b)))
# Erdos-Mordell: random triangle, random interior point
V=rng.standard_normal((N,3,2)); w=rng.dirichlet([1,1,1],N); Pt=(w[:,:,None]*V).sum(1)
def dist_line(P,U,W):
    d=W-U; return np.abs(d[:,0]*(P-U)[:,1]-d[:,1]*(P-U)[:,0])/np.linalg.norm(d,axis=1)
A_,B_,C_=V[:,0],V[:,1],V[:,2]
pa,pb,pc=dist_line(Pt,B_,C_),dist_line(Pt,C_,A_),dist_line(Pt,A_,B_)
RA,RB,RC=[np.linalg.norm(Pt-X,axis=1) for X in (A_,B_,C_)]
la,lb,lc=np.linalg.norm(B_-C_,axis=1),np.linalg.norm(C_-A_,axis=1),np.linalg.norm(A_-B_,axis=1)
area=0.5*np.abs((B_-A_)[:,0]*(C_-A_)[:,1]-(B_-A_)[:,1]*(C_-A_)[:,0])
ok("Erdos-Mordell",(RA+RB+RC-2*(pa+pb+pc))/(la+lb+lc))
ok("EM lemma",(la*RA-lc*pb-lb*pc)/(la+lb+lc)**2)
ok("sum a PA>=4D",(la*RA+lb*RB+lc*RC-4*area)/(la+lb+lc)**2)
ok("prod PA>=8prod p",(RA*RB*RC-8*pa*pb*pc)/(la+lb+lc)**3)
# ---- Ch4 problems
P=pos(); 
chk("P5",lambda a,b,c:math.sqrt(6)-(np.sqrt(a+b)+np.sqrt(b+c)+np.sqrt(c+a)),norm_sum(P,1))
chk("E2.b26",lambda a,b,c:a*a/(a*a+2*b*c)+b*b/(b*b+2*c*a)+c*c/(c*c+2*a*b)-1,P)
Pn=P/np.sqrt((P**2).sum(1,keepdims=True)/3)
chk("P7",lambda a,b,c:1/(1+a*b)+1/(1+b*c)+1/(1+c*a)-1.5,Pn)
u=rng.standard_normal((N,3)); u/=np.linalg.norm(u,axis=1,keepdims=True); near("P8 max = sqrt2/2",np.max(u[:,0]*u[:,1]+u[:,1]*u[:,2]),math.sqrt(2)/2)
chk("P9",lambda a,b,c:np.sqrt(a)+np.sqrt(b)+np.sqrt(c)-(a*b+b*c+c*a),norm_sum(P,3))
chk("E1.40",lambda a,b,c:a/b+b/c+c/a-(a+b+c)/np.cbrt(a*b*c),P)
chk("P11",lambda a,b,c:(a+b)*(b+c)*(c+a)-2*(1+a+b+c),norm_prod(P))
chk("P15",lambda a,b,c:(a**3/(a*a+a*b+b*b)+b**3/(b*b+b*c+c*c)+c**3/(c*c+c*a+a*a))/(a+b+c)-1/3,P)
U=rng.uniform(0,1,(N,3)); chk("P16",lambda a,b,c:2-(a/(b*c+1)+b/(c*a+1)+c/(a*b+1)),U)
W=rng.uniform(0.34,0.999,(N,3)); W[:,2]=1/(2-1/W[:,0]-1/W[:,1]) if False else W[:,2]
X1=np.exp(rng.uniform(-5,2,(N,2)))+1; inv=2-1/X1[:,0]-1/X1[:,1]; m=(inv>0)&(inv<1); X3=np.column_stack([X1[m],1/inv[m]])
chk("P17 Iran98",lambda x,y,z:np.sqrt(x+y+z)-(np.sqrt(x-1)+np.sqrt(y-1)+np.sqrt(z-1)),X3)
chk("IMO 2000 (Ch2 example)",lambda a,b,c:1-(a-1+1/b)*(b-1+1/c)*(c-1+1/a),norm_prod(P))
Rl=rng.uniform(-5,5,(N,2)); z=1/(Rl[:,0]*Rl[:,1]); X4=np.column_stack([Rl,z]); X4=X4[np.all(np.abs(X4-1)>1e-3,1)]
chk("P20 IMO08",lambda x,y,z:x*x/(x-1)**2+y*y/(y-1)**2+z*z/(z-1)**2-1,X4)
Pz=P*np.maximum(1,1/np.prod(P,1,keepdims=True)**(1/3))*rng.uniform(1,1.5,(N,1))
chk("IMO 2005 (Ch1 example)",lambda x,y,z:sum((u**5-u*u)/(u**5+v*v+w*w) for u,v,w in [(x,y,z),(y,z,x),(z,x,y)]),Pz)
X2=np.exp(rng.uniform(-8,3,(N,2))); chk("P23",lambda x,y:x**y+y**x-1,X2)
xs=np.linspace(1e-4,math.pi/2-1e-4,10000); ok("sin x+tan x>2x on (0,pi/2)",np.sin(xs)+np.tan(xs)-2*xs)
ok("sum k/(k^4+k^2+1) < 1/2",[0.5-sum(k/(k**4+k*k+1) for k in range(1,n)) for n in [10,100,1000]])
# ---- Appendix A summary sheet: each general statement, tested in more variables than the chapter examples
from itertools import permutations
M=100000
def okr(name,v,scale=1.0):
    v=np.asarray(v,float); v=v[np.isfinite(v)]; m=v.min()
    good=m>=-1e-9*max(1.0,scale)
    print(("OK " if good else "FAIL"),f"{name:40s} min={m:.3e}")
    if not good: fails.append(name)
def posn(n,M=M):
    X=np.exp(rng.uniform(-3,3,(M,n))); X[:M//4]=1+0.05*rng.standard_normal((M//4,n)); return np.abs(X)+1e-12
X5=posn(5); Y5=posn(5); W5=rng.dirichlet(np.ones(5),M)
am=X5.mean(1); gm=np.exp(np.log(X5).mean(1))
okr("Sheet AM-GM n=5",(am-gm)/am)
okr("Sheet weighted AM-GM n=5",((W5*X5).sum(1)-np.exp((W5*np.log(X5)).sum(1)))/X5.max(1))
def Mp(X,W,p): return np.exp((W*np.log(X)).sum(1)) if p==0 else ((W*X**p).sum(1))**(1/p)
ps=[-3,-1,-0.5,0,0.5,1,2,3.5]
for i in range(len(ps)-1):
    okr(f"Sheet power means M_{ps[i+1]}>=M_{ps[i]}",(Mp(X5,W5,ps[i+1])-Mp(X5,W5,ps[i]))/X5.max(1))
A5=rng.uniform(-5,5,(M,5)); B5=rng.uniform(-5,5,(M,5))
okr("Sheet Cauchy-Schwarz n=5 (reals)",((A5**2).sum(1)*(B5**2).sum(1)-(A5*B5).sum(1)**2)/((A5**2).sum(1)*(B5**2).sum(1)))
okr("Sheet Engel n=5",((A5**2/Y5).sum(1)-A5.sum(1)**2/Y5.sum(1))/((A5**2/Y5).sum(1)+1))
As=np.sort(A5,1); Bs=np.sort(B5,1)
okr("Sheet Chebyshev n=5 similarly ordered",(5*(As*Bs).sum(1)-As.sum(1)*Bs.sum(1))/100)
okr("Sheet Chebyshev n=5 opposite (reversed)",(As.sum(1)*Bs.sum(1)-5*(As*Bs[:,::-1]).sum(1))/100)
perm=np.argsort(rng.uniform(size=(M,5)),1); Bp=np.take_along_axis(Bs,perm,1)
okr("Sheet rearrangement same>=any",((As*Bs).sum(1)-(As*Bp).sum(1))/100)
okr("Sheet rearrangement any>=opposite",((As*Bp).sum(1)-(As*Bs[:,::-1]).sum(1))/100)
for p in [1.3,2,3,7]:
    q=p/(p-1); a_,b_=X5,Y5
    okr(f"Sheet Holder p={p}",(((a_**p).sum(1))**(1/p)*((b_**q).sum(1))**(1/q)-(a_*b_).sum(1))/(a_*b_).sum(1))
Z5=posn(5)
okr("Sheet Holder 3 sequences n=5",(X5.sum(1)*Y5.sum(1)*Z5.sum(1)-np.cbrt(X5*Y5*Z5).sum(1)**3)/(X5.sum(1)*Y5.sum(1)*Z5.sum(1)))
okr("Sheet Minkowski n=5 (reals)",(np.sqrt(A5**2+B5**2).sum(1)-np.sqrt(A5.sum(1)**2+B5.sum(1)**2))/10)
for nm,f in [("exp",np.exp),("t^4",lambda t:t**4),("|t|",np.abs),("t log t",lambda t:np.where(t>0,t*np.log(np.abs(t)+1e-300),np.nan))]:
    Xr=A5 if nm!="t log t" else X5
    okr(f"Sheet Jensen f={nm}",((W5*f(Xr)).sum(1)-f((W5*Xr).sum(1)))/(1+np.abs(f(Xr)).max(1)))
# Karamata: y = D x with D doubly stochastic is majorised by x (Hardy-Littlewood-Polya)
D=sum(np.eye(5)[np.argsort(rng.uniform(size=(M,5)),1)] for _ in range(4))/4  # average of 4 random permutation matrices
Yk=np.einsum('mij,mj->mi',D,A5)
xs=-np.sort(-A5,1); ys=-np.sort(-Yk,1)
okr("Sheet majorisation generated (partial sums)",(np.cumsum(xs,1)-np.cumsum(ys,1))[:,:4].min(1)/10)
for nm,f in [("exp",np.exp),("t^4",lambda t:t**4),("|t|^3",lambda t:np.abs(t)**3)]:
    okr(f"Sheet Karamata f={nm}",(f(A5).sum(1)-f(Yk).sum(1))/(1+f(A5).sum(1)))
from math import comb
E=np.zeros((M,6)); E[:,0]=1
for j in range(5): E[:,1:]=E[:,1:]+X5[:,j:j+1]*E[:,:-1]  # e_k via polynomial expansion
S=np.column_stack([E[:,k]/comb(5,k) for k in range(6)])
for k in range(1,5): okr(f"Sheet Newton S_{k}^2>=S_{k-1}S_{k+1} n=5",(S[:,k]**2-S[:,k-1]*S[:,k+1])/S[:,k]**2)
for k in range(1,5): okr(f"Sheet Maclaurin S_{k}^(1/{k})>=S_{k+1}^(1/{k+1})",(S[:,k]**(1/k)-S[:,k+1]**(1/(k+1)))/S[:,1])
P3=posn(3); P3[M//2:,2]=0; a3,b3,c3=P3.T
for t in [0.3,1,2,3.7]:
    okr(f"Sheet Schur t={t}",(a3**t*(a3-b3)*(a3-c3)+b3**t*(b3-a3)*(b3-c3)+c3**t*(c3-a3)*(c3-b3))/(a3+b3+c3)**(t+2))
Q3=posn(3); al=rng.uniform(0,5,(2000,3)); cnt=0
for i in range(2000):
    alpha=al[i]; Dm=np.mean([np.eye(3)[list(rng.permutation(3))] for _ in range(3)],0); beta=Dm@alpha
    def br(e,X=Q3[:2000]): return np.mean([np.prod(X**np.array([e[s] for s in pm]),1) for pm in permutations(range(3))],0)
    v=(br(alpha)-br(beta))/(br(alpha)+1e-300); cnt+=int(v.min()<-1e-9)
print(("OK " if cnt==0 else "FAIL"),f"{'Sheet Muirhead (2000 random alpha>beta)':40s} violations={cnt}")
if cnt: fails.append("Sheet Muirhead")
x=rng.uniform(-0.999,20,M)
for al_ in [-2.5,-0.5,0,1,1.5,3]: okr(f"Sheet Bernoulli alpha={al_}",((1+x)**al_-1-al_*x)/(1+np.abs(1+al_*x)))
for al_ in [0.2,0.5,0.9]: okr(f"Sheet Bernoulli reversed alpha={al_}",(1+al_*x-(1+x)**al_)/(1+x))

print(f"\nnumeric.py: {len(fails)} failed" + (": "+", ".join(fails) if fails else ""))
sys.exit(1 if fails else 0)
