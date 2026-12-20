import numpy as np, math
rng=np.random.default_rng(1)
N=400000
def pos(n=3):
    # mixture: wide log-uniform + near-equal + near-zero
    X=np.exp(rng.uniform(-4,4,(N,n)))
    X[:N//4]=1+0.05*rng.standard_normal((N//4,n)); X=np.abs(X)+1e-9
    X[N//4:N//2,0]*=1e-3
    return X
results=[]
def chk(name,f,X,tol=1e-9):
    v=f(*X.T); m=np.nanmin(v); results.append((name,m)); 
    flag="OK " if m>=-tol*max(1,np.nanmax(np.abs(v))*1e-6) else "FAIL"
    print(f"{flag} {name:40s} min={m:.3e}")
def norm_sum(X,s):  return X*(s/X.sum(1,keepdims=True))
def norm_prod(X):   return X/np.prod(X,1,keepdims=True)**(1/X.shape[1])
P=pos(); a,b,c=P.T
# ---- Ch1
chk("E1.1",lambda a,b,c:(a+b)*(b+c)*(c+a)/(8*a*b*c)-1,P)
chk("E1.2",lambda a,b,c:a/b+b/c+c/a-3,P)
x=np.exp(rng.uniform(-5,5,N)); print("E1.3 min",np.min(x**2+2/x))
chk("E1.4",lambda a,b,c:(1/a-1)*(1/b-1)*(1/c-1)-8,norm_sum(P,1))
chk("E1.5",lambda a,b,c:(a**3+b**3+c**3-a*a*b-b*b*c-c*c*a)/(a**3+b**3+c**3),P)
chk("E1.6",lambda a,b,c:a*a+b*b+c*c-a-b-c,norm_prod(P))
for n in range(1,200): assert (1+1/n)**n<(1+1/(n+1))**(n+1)
t=rng.uniform(1e-6,1-1e-6,N); print("E1.8 min",np.min((t+1/t)*((1-t)+1/(1-t))), 25/4)
chk("E1.9",lambda a,b,c:1/a+1/b+1/c-9,norm_sum(P,1))
chk("E1.11",lambda a,b,c:a/(b+2*c)+b/(c+2*a)+c/(a+2*b)-1,P)
chk("E1.12",lambda a,b,c:(a*a/b+b*b/c+c*c/a)/(a+b+c)-1,P)
chk("E1.13",lambda a,b,c:(a**3/(b+c)+b**3/(c+a)+c**3/(a+b))/(a*a+b*b+c*c)-0.5,P)
u=rng.standard_normal((N,3)); u/=np.linalg.norm(u,axis=1,keepdims=True); print("E1.14 max",np.max(u@np.array([3,4,12])))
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
X=from_tan_half(T); print("xy+yz+zx=1 check",np.max(np.abs(X[:,0]*X[:,1]+X[:,1]*X[:,2]+X[:,2]*X[:,0]-1)))
chk("E2.10",lambda x,y,z:3*math.sqrt(3)/4-(x/(1+x*x)+y/(1+y*y)+z/(1+z*z)),X)
# acute triangles
A=rng.uniform(0,math.pi/2,(N,2)); A=A[A.sum(1)>math.pi/2]; C=math.pi-A.sum(1); Ang=np.column_stack([A,C])
cs=np.cos(Ang); print("x2+y2+z2+2xyz=1 check",np.max(np.abs((cs**2).sum(1)+2*cs.prod(1)-1)))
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
def ok(name,v): m=np.min(v); print(("OK " if m>=-1e-9 else "FAIL"),f"{name:40s} min={m:.3e}")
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
chk("P6",lambda a,b,c:a*a/(a*a+2*b*c)+b*b/(b*b+2*c*a)+c*c/(c*c+2*a*b)-1,P)
Pn=P/np.sqrt((P**2).sum(1,keepdims=True)/3)
chk("P7",lambda a,b,c:1/(1+a*b)+1/(1+b*c)+1/(1+c*a)-1.5,Pn)
u=rng.standard_normal((N,3)); u/=np.linalg.norm(u,axis=1,keepdims=True); print("P8 max",np.max(u[:,0]*u[:,1]+u[:,1]*u[:,2]),math.sqrt(2)/2)
chk("P9",lambda a,b,c:np.sqrt(a)+np.sqrt(b)+np.sqrt(c)-(a*b+b*c+c*a),norm_sum(P,3))
chk("P10",lambda a,b,c:a/b+b/c+c/a-(a+b+c)/np.cbrt(a*b*c),P)
chk("P11",lambda a,b,c:(a+b)*(b+c)*(c+a)-2*(1+a+b+c),norm_prod(P))
chk("P15",lambda a,b,c:(a**3/(a*a+a*b+b*b)+b**3/(b*b+b*c+c*c)+c**3/(c*c+c*a+a*a))/(a+b+c)-1/3,P)
U=rng.uniform(0,1,(N,3)); chk("P16",lambda a,b,c:2-(a/(b*c+1)+b/(c*a+1)+c/(a*b+1)),U)
W=rng.uniform(0.34,0.999,(N,3)); W[:,2]=1/(2-1/W[:,0]-1/W[:,1]) if False else W[:,2]
X1=np.exp(rng.uniform(-5,2,(N,2)))+1; inv=2-1/X1[:,0]-1/X1[:,1]; m=(inv>0)&(inv<1); X3=np.column_stack([X1[m],1/inv[m]])
chk("P17 Iran98",lambda x,y,z:np.sqrt(x+y+z)-(np.sqrt(x-1)+np.sqrt(y-1)+np.sqrt(z-1)),X3)
chk("P19 IMO00",lambda a,b,c:1-(a-1+1/b)*(b-1+1/c)*(c-1+1/a),norm_prod(P))
Rl=rng.uniform(-5,5,(N,2)); z=1/(Rl[:,0]*Rl[:,1]); X4=np.column_stack([Rl,z]); X4=X4[np.all(np.abs(X4-1)>1e-3,1)]
chk("P20 IMO08",lambda x,y,z:x*x/(x-1)**2+y*y/(y-1)**2+z*z/(z-1)**2-1,X4)
Pz=P*np.maximum(1,1/np.prod(P,1,keepdims=True)**(1/3))*rng.uniform(1,1.5,(N,1))
chk("P21 IMO05",lambda x,y,z:sum((u**5-u*u)/(u**5+v*v+w*w) for u,v,w in [(x,y,z),(y,z,x),(z,x,y)]),Pz)
X2=np.exp(rng.uniform(-8,3,(N,2))); chk("P23",lambda x,y:x**y+y**x-1,X2)
xs=np.linspace(1e-4,math.pi/2-1e-4,10000); assert np.all(np.sin(xs)+np.tan(xs)>2*xs)
print("P12",max(sum(k/(k**4+k*k+1) for k in range(1,n)) for n in [10,100,1000]))
