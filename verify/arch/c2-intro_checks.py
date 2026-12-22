import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of the Introduction to Chapter 2 (section c2-intro)
a, b, c, t, s, k, x, y = sp.symbols('a b c t s k x y', real=True)
sq3 = math.sqrt(3)
S3n = norm_sum(nonneg3(), 3.0)
S1n = norm_sum(nonneg3(), 1.0)
P3 = pos3()
def box(N=N):
    B = rng.uniform(0, 1, (N, 3)); q = N//4
    B[:q] = np.round(B[:q]); B[q:2*q, 1:] = 0.0; return B
# T01  a+b+c+abc=4  =>  a+b+c >= ab+bc+ca
_A = rng.uniform(0, 4, (N, 2)); _A = _A[_A.sum(1) <= 4]
_A[:len(_A)//6, 1] = 0.0
_c = (4-_A[:,0]-_A[:,1])/(1+_A[:,0]*_A[:,1]); C01 = np.column_stack([_A, _c])
chk("T01 constraint holds", lambda a,b,c: 1e-12-abs(a+b+c+a*b*c-4), C01)
chk("T01 p >= q", lambda a,b,c: a+b+c-(a*b+b*c+c*a), C01)
ident("T01 two-equal line", sp.factor((1+t**2)*(2*t+2*(2-t)/(1+t**2)-t**2-4*t*(2-t)/(1+t**2))) - (t-1)**2*(4-t**2))
p_ = sp.symbols('p_')
ident("T01 Schur with r=4-p", 4*p_**2-p_**3-9*(4-p_) - (4-p_)*(p_-3)*(p_+3))
ident("T01 p>=3 factor", p_**3+27*p_-108 - (p_-3)*(p_**2+3*p_+36))
close("T01 equality (1,1,1)", 3-3, 0); close("T01 equality (2,2,0): p-q", 4-4, 0)
close("T01 (2,2,0) satisfies constraint", 2+2+0+0, 4)
_r2=math.sqrt(2); close("T01 p56 variation: constraint and q-r at (sqrt2,sqrt2,0)", (_r2**2*2+0-4)**2 + _r2*_r2, 2.0)
# T02
B = box()
chk("T02 a+b+c-ab-bc-ca <= 1", lambda a,b,c: 1-(a+b+c-a*b-b*c-c*a), B)
ident("T02 identity", a+b+c-(a*b+b*c+c*a) - (1-a*b*c-(1-a)*(1-b)*(1-c)))
close("T02 edge equality", 1+0.37-0.37, 1)
# T03
Y = reals(3); Y = Y*np.sqrt(2/(Y**2).sum(1))[:, None]
chk("T03 a+b+c-abc <= 2 (reals, sum sq 2)", lambda a,b,c: 2-(a+b+c-a*b*c), Y)
ident("T03 CS product", (2+2*t)*(2-2*t+t**2) - (4+2*t**2*(t-1)))
close("T03 centre value", 3*math.sqrt(2/3)-(2/3)**1.5, math.sqrt(6)-(2/3)*math.sqrt(2/3))
true("T03 centre < 2", 3*math.sqrt(2/3)-(2/3)**1.5 < 2)
# T04
chk("T04 sum a^3/(a^2+2b^2) >= s/3", lambda a,b,c: a**3/(a*a+2*b*b)+b**3/(b*b+2*c*c)+c**3/(c*c+2*a*a)-(a+b+c)/3, P3)
fa = a**3/(a**2+2*b**2)
close("T04 d/da at a=b", sp.diff(fa, a).subs({a: 1, b: 1}), 7/9); close("T04 d/db at a=b", sp.diff(fa, b).subs({a: 1, b: 1}), -4/9)
ident("T04 lemma identity", fa-(7*a-4*b)/9 - 2*(a-b)**2*(a+4*b)/(9*(a**2+2*b**2)))
true("T04 naive lemma false at (1,2)", 1/9 < 1/3)
fk = a**3/(a**2+k*b**2)
ident("T04 forced derivatives", sp.diff(fk, a).subs(b, a) - (3*k+1)/(1+k)**2)
ident("T04 forced derivatives b", sp.diff(fk, b).subs(b, a) + 2*k/(1+k)**2)
ident("T04 family identity", fk-((3*k+1)*a-2*k*b)/(1+k)**2 - k*(a-b)**2*((k-1)*a+2*k*b)/((1+k)**2*(a**2+k*b**2)))
kk = 0.5; aa, bb = 3.0, 1.0
true("T04 k<1 lemma fails", aa**3/(aa**2+kk*bb**2) < ((3*kk+1)*aa-2*kk*bb)/(1+kk)**2)
# T05
f5 = (x+1)/(x**2+1)
close("T05 slope", sp.diff(f5, x).subs(x, 1), -0.5)
ident("T05 odd contact", (3-x)/2 - f5 + (x-1)**3/(2*(x**2+1)))
v = sp.Rational(55, 61)+sp.Rational(380, 181)
true("T05 counterexample", v > 3 and v == sp.Rational(33135, 11041), str(v))
close("T05 terms", 2.2/2.44+2*1.9/1.81, float(v))
# T06
chk("T06 sum 1/(a^2-a+3) <= 1", lambda a,b,c: 1-(1/(a*a-a+3)+1/(b*b-b+3)+1/(c*c-c+3)), S3n)
ident("T06 tangent", (4-x)/9 - 1/(x**2-x+3) - (x-1)**2*(3-x)/(9*(x**2-x+3)))
close("T06 trap value", sp.Rational(1,5)+1, 1.2)
chk("T06 reduced inequality reversed (Jensen)", lambda a,b,c: 1/(a+2)+1/(b+2)+1/(c+2)-1, S3n)
# T07
R1 = norm_prod(pos3())
chk("T07 sum a^3 >= sum a^2 | abc=1", lambda a,b,c: a**3+b**3+c**3-(a*a+b*b+c*c), R1)
true("T07 scaling fails", 3/8 < 3/4)
chk("T07 Chebyshev step", lambda a,b,c: 3*(a**3+b**3+c**3)-(a+b+c)*(a*a+b*b+c*c), P3)
chk("T07 var sum 3", lambda a,b,c: a**3+b**3+c**3-(a*a+b*b+c*c), norm_sum(pos3(), 3.0))
Qn = pos3(); Qn = Qn*np.sqrt(3/(Qn[:,0]*Qn[:,1]+Qn[:,1]*Qn[:,2]+Qn[:,2]*Qn[:,0]))[:, None]
chk("T07 var q=3", lambda a,b,c: a**3+b**3+c**3-(a*a+b*b+c*c), Qn)
chk("T07 var sum sq 3", lambda a,b,c: a**3+b**3+c**3-(a*a+b*b+c*c), norm_sq(pos3(), 3.0))
true("T07 var sum 3/2 fails", 3*0.5**3 < 3*0.5**2)
# T08
ident("T08 identity", 2*(x**3+y**3)-(x+y)*(x**2+y**2) - (x+y)*(x-y)**2)
X2 = norm_sum(np.abs(pos(2))+0, 2.0)
chk("T08 x+y=2", lambda x,y: x**3+y**3-x*x-y*y, X2)
# T09
chk("T09 q <= p | sum sq 3", lambda a,b,c: (a+b+c)-(a*b+b*c+c*a), norm_sq(pos3(), 3.0))
ident("T09 factor", (s**2-3)/2 - s - (s-3)*(s+1)/2)
# T10
ident("T10 identity", sp.expand(a*b*c*(b/a+c/b+a/c-a/b-b/c-c/a)) - sp.expand((a-b)*(b-c)*(a-c)))
O = np.sort(pos3(), 1)[:, ::-1]
chk("T10 ordered", lambda a,b,c: (b/a+c/b+a/c)-(a/b+b/c+c/a), O)
true("T10 other order reverses", 3+1/2+2/3 > 1/3+2+3/2)
ident("T10 var", a**2*b+b**2*c+c**2*a-(a*b**2+b*c**2+c*a**2) + (a-b)*(b-c)*(c-a))
# T11
ident("T11 two-equal", t**3+t**2*(3-2*t)+(3-2*t)**2*t - (3*t**3-9*t**2+9*t))
close("T11 at 3/2", 3*1.5**3-9*1.5**2+9*1.5, 27/8)
chk("T11 max 4", lambda a,b,c: 4-(a*a*b+b*b*c+c*c*a), S3n)
chk("T11 with abc (e2-32)", lambda a,b,c: 4-(a*a*b+b*b*c+c*c*a+a*b*c), S3n)
ident("T11 rotation identity", b*(a+c)**2-(a**2*b+b**2*c+c**2*a+a*b*c) - c*(a-b)*(b-c))
close("T11 (2,1,0)", 4*1, 4)
# T12
chk("T12 max (a-b)(b-c)(c-a)", lambda a,b,c: sq3/18-(a-b)*(b-c)*(c-a), S1n)
ident("T12 one-variable", sp.sqrt(3)/18 - 2*s*(sp.Rational(1,4)-s**2) - 2*(s-1/(2*sp.sqrt(3)))**2*(s+1/sp.sqrt(3)))
al, be = (3-sq3)/6, (3+sq3)/6
close("T12 attained", (al-be)*(be-0)*(0-al), sq3/18)
close("T12 attained shift", (0-al)*(al-be)*(be-0), sq3/18)
# T13
chk("T13 > 1", lambda a,b,c: a/(a+b)+b/(b+c)+c/(c+a)-1, P3)
chk("T13 < 2", lambda a,b,c: 2-(a/(a+b)+b/(b+c)+c/(c+a)), P3)
ident("T13 S+S'=3", a/(a+b)+b/(b+c)+c/(c+a)+b/(a+b)+c/(b+c)+a/(c+a) - 3)
ident("T13 two-equal constant", sp.Rational(1,2)+1/(1+t)+t/(t+1) - sp.Rational(3,2))
tt = 1e-6; close("T13 limit 2", 2/(1+tt)+tt*tt/(1+tt*tt), 2, 1e-5)
tt = 1e6; close("T13 limit 1", 2/(1+tt)+tt*tt/(1+tt*tt), 1, 1e-5)
# T14  triangle: sum (a/(b+c))^2 < 2
chk("T14 triangle < 2", lambda a,b,c: 2-((a/(b+c))**2+(b/(c+a))**2+(c/(a+b))**2), triangles())
chk("T14 termwise x^2 < 2a/p", lambda a,b,c: 2*a/(a+b+c)-(a/(b+c))**2, triangles())
e_ = 1e-7; close("T14 degenerate limit", 2/(1+e_)**2+e_**2/4, 2, 1e-5)
# T15
chk("T15 > 1", lambda x,y,z: 1/(1+x)+1/(1+y)+1/(1+z)-1, R1)
chk("T15 < 2", lambda x,y,z: 2-(1/(1+x)+1/(1+y)+1/(1+z)), R1)
ident("T15 substitution", (1/(1+(a/b))) - b/(a+b))
# T16
true("T16 scaling counterexample", 3*0.25 < 1.5)
Xg = pos3(); Xg = Xg[Xg.sum(1) >= 3]
chk("T16 true when a+b+c>=3", lambda a,b,c: a*a+b*b+c*c-(a+b+c), Xg)
# T17
Z = norm_sq(nonneg3(), 3.0)
chk("T17 a+b+c-abc <= sqrt6", lambda a,b,c: math.sqrt(6)-(a+b+c-a*b*c), Z)
close("T17 boundary value", 2*math.sqrt(1.5), math.sqrt(6))
true("T17 decoy false", math.sqrt(6) > 2)
ident("T17 CS product", (3+2*t)*(2-2*t+t**2) - (6-t*(2+t-2*t**2)))
# T18
for n in [4, 5, 6, 7, 9]:
    X = norm_sum(np.abs(pos(n, N//4)), 1.0)
    chk(f"T18 cyclic sum <= 1/4, n={n}", lambda *c: 0.25 - sum(c[i]*c[(i+1) % n] for i in range(n)), X)
X = norm_sum(pos(3), 1.0)
chk("T18 n=3 <= 1/3", lambda a,b,c: 1/3-(a*b+b*c+c*a), X)
true("T18 n=3 exceeds 1/4 at centre", 1/3 > 1/4)
x1, x2, x3, x4, x5 = sp.symbols('x1:6')
ident("T18 n=4 identity", x1*x2+x2*x3+x3*x4+x4*x1 - (x1+x3)*(x2+x4))
old = x5*x1+x1*x2+x2*x3   # k=1: neighbours x5 (k-1), x2 (k+1), x3 (k+2)
new = x5*(x1+x2)+(x1+x2)*x3
ident("T18 merge change", new-old - (x2*(x5-x1)+x1*x3))
close("T18 n=4 family", (0.1+0.4)*(0.3+0.2), 0.25)
# T19
kc = 2*math.sqrt(3)-3
cc_ = (3-t**2)/(2*t)
ident("T19 two-equal line", 2*t*((2*t+cc_-3)-k*(1-t*t*cc_)) - (t-1)**2*(3-k*t*(t+2)))
close("T19 constant", 3/(math.sqrt(3)*(math.sqrt(3)+2)), kc)
Xq = nonneg3(); qq = Xq[:,0]*Xq[:,1]+Xq[:,1]*Xq[:,2]+Xq[:,2]*Xq[:,0]; Xq = Xq*np.sqrt(3/qq)[:, None]
chk("T19 k=2sqrt3-3", lambda a,b,c: (a+b+c-3)-kc*(1-a*b*c), Xq)
v = 2*math.sqrt(3)-3-(kc+0.01)
true("T19 larger k fails at (sqrt3,sqrt3,0)", v < 0)
close("T19 equality boundary", 2*math.sqrt(3)-3, kc*(1-0))
# T20
chk("T20 sum x^2y^2 <= 1/16", lambda x,y,z: 1/16-(x*x*y*y+y*y*z*z+z*z*x*x), S1n)
close("T20 centre", 3/81, 1/27)
O = np.sort(S1n, 1)[:, ::-1]
chk("T20 mixing step", lambda x,y,z: (x+z/2)**2*(y+z/2)**2-(x*x*y*y+y*y*z*z+z*z*x*x), O)

# Olympiad problems
R1o = norm_prod(pos3())
chk("O1 ISL1998 A3", lambda x,y,z: x**3/((1+y)*(1+z))+y**3/((1+z)*(1+x))+z**3/((1+x)*(1+y))-0.75, R1o)
close("O1 step", 0.75*3-(6+2*3)/8, 0.75)
P2 = rng.uniform(0, 2, (N, 2)); P2 = P2[P2[:,0]**2+P2[:,1]**3 >= P2[:,0]**3+P2[:,1]**4]
chk("O2 Russia1999", lambda x,y: 2-(x**3+y**3), P2)
for ex_, rhs in [(t**4-t**3-(t**3-t**2), t**2*(t-1)**2), (t**3-t**2-(t**2-t), t*(t-1)**2), (t**2-t-(t-1), (t-1)**2)]:
    ident("O2 rung", ex_-rhs)
Za = pos3(); Za = Za*(1/Za).sum(1, keepdims=True)
chk("O3 APMO2002", lambda a,b,c: np.sqrt(a+b*c)+np.sqrt(b+c*a)+np.sqrt(c+a*b)-np.sqrt(a*b*c)-np.sqrt(a)-np.sqrt(b)-np.sqrt(c), Za)
ident("O3 factor", x*(x+y+t)+y*t - (x+y)*(x+t))
close("O3 equality", 3*math.sqrt(3+9), math.sqrt(27)+3*math.sqrt(3))
D4 = norm_sum(np.column_stack([nonneg3(), pos(2)[:, 0]]), 1.0)
def isl93(a, b, c, d): return 1/27+176/27*a*b*c*d-(a*b*c+b*c*d+c*d*a+d*a*b)
chk("O4 ISL1993", isl93, D4)
close("O4 centre", 1/16-176/(27*256), 1/27)
true("O4 coefficient nonzero", abs(2/3-176/243) > 0.01)
T3 = triangles(); T3 = T3/T3.sum(1, keepdims=True)
for n in [2, 3, 4, 7]:
    chk(f"O5 APMO2003 n={n}", lambda a,b,c: 1+2**(1/n)/2-((a**n+b**n)**(1/n)+(b**n+c**n)**(1/n)+(c**n+a**n)**(1/n)), T3)
    Y = rng.uniform(0, 1, (N, 2)); xx = np.maximum(Y[:,0], Y[:,1]); yy = np.minimum(Y[:,0], Y[:,1])
    true(f"O5 chord n={n}", np.all((xx**n+yy**n)**(1/n) <= xx+(2**(1/n)-1)*yy+1e-12))
ident("O5 sum identity", ((a+k*b)+(b+k*c)+(a+k*c) - ((1+k)+(1-k)*(a-c))).subs(b, 1-a-c))
finish()
