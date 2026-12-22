import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of section c1-jensen
x, t, u, k, lam = sp.symbols('x t u k lam', positive=True)
a_, b_, c_ = sp.symbols('a b c', positive=True)
sq3 = math.sqrt(3)
P3 = pos3()
S1 = norm_sum(pos3(), 1.0)
S3 = norm_sum(pos3(), 3.0)
A = triangle_angles()
Aac = triangle_angles(acute=True)

# T01 sum a^2/(b+c)^2 >= 3/4 (Jensen, f = x^2/(1-x)^2)
chk("T01 sum a^2/(b+c)^2 >= 3/4", lambda a,b,c: a*a/(b+c)**2+b*b/(c+a)**2+c*c/(a+b)**2-0.75, P3)
ident("T01 f'", sp.diff(x**2/(1-x)**2, x) - 2*x/(1-x)**3)
ident("T01 f''", sp.diff(x**2/(1-x)**2, x, 2) - (2+4*x)/(1-x)**4)
close("T01 equality", 3*((1/3)/(2/3))**2, 3/4)
for n in [3,4,6]:
    X = norm_sum(pos(n), 1.0)
    chk(f"T01 variation n={n}", lambda *c: sum(ci**2/(1-ci)**2 for ci in c) - n/(n-1)**2, X)
for kk in [1, 1.5, 3]:
    chk(f"T01 variation k={kk}", lambda a,b,c: (a/(b+c))**kk+(b/(c+a))**kk+(c/(a+b))**kk-3/2**kk, P3)
ee = 1e-6
true("T01 k=1/2 decoy fails", 2*math.sqrt(1/(1+ee)) + math.sqrt(ee/2) < 3/math.sqrt(2))
true("T01 k=1/2 f concave near 0", float(sp.diff(sp.sqrt(x/(1-x)), x, 2).subs(x, sp.Rational(1,100))) < 0)
chk("T06 k=2 (= c1cs-03)", lambda a,b,c: a/(b+c)**2+b/(c+a)**2+c/(a+b)**2-9/(4*(a+b+c)), P3)
for kk in [0.5, 1, 3]:
    chk(f"T06 k={kk}", lambda a,b,c: a/(b+c)**kk+b/(c+a)**kk+c/(a+b)**kk-1.5**kk, S1)
# T02
for n in [2,3,5]:
    X = norm_sum(pos(n), 1.0)
    chk(f"T02 n={n}", lambda *c: sum((1+ci)/(1-ci) for ci in c) - n*(n+1)/(n-1), X)
ident("T02 f''", sp.diff((1+x)/(1-x), x, 2) - 4/(1-x)**3)
# T03
chk("T03 prod(a+1/a)>=1000/27", lambda a,b,c: (a+1/a)*(b+1/b)*(c+1/c)-1000/27, S1)
ident("T03 f''", sp.diff(sp.log(x+1/x), x, 2) - (2*(1-x**2)/(1+x**2)**2 + 1/x**2))
ident("T03 f'' numerator", sp.together(2*(1-x**2)/(1+x**2)**2 + 1/x**2) - (1+4*x**2-x**4)/(x**2*(1+x**2)**2))
true("T03 sign change at x^2=2+sqrt5", abs((2+math.sqrt(5))**2-4*(2+math.sqrt(5))-1) < 1e-9)
chk("T03 remark sum 3: prod >= 8", lambda a,b,c: (a+1/a)*(b+1/b)*(c+1/c)-8, S3)
# T04 log-sum
for n in [2,3,5]:
    X = pos(2*n)
    def ls(*c, n=n):
        aa = np.array(c[:n]); bb = np.array(c[n:]); Aa = aa.sum(0); Bb = bb.sum(0)
        return (aa*np.log(aa/bb)).sum(0) - Aa*np.log(Aa/Bb)
    chk(f"T04 log-sum n={n}", ls, X)
ident("T04 phi''", sp.diff(x*sp.log(x), x, 2) - 1/x)
close("T04 equality proportional", (2*math.log(2/1)+4*math.log(4/2)) - 6*math.log(6/3), 0)
# T05
X = pos3(); X = X*(6/(X[:,0]+2*X[:,1]+3*X[:,2]))[:,None]
chk("T05 weighted", lambda x,y,z: 1/(1+x)+2/(1+y)+3/(1+z)-3, X)
# T07
for L in [8, 9, 12, 30, 100]:
    chk(f"T07 lambda={L}", lambda a,b,c: math.sqrt((1+L)/9)*(a+b+c)**2-(a*np.sqrt(a*a+L*b*c)+b*np.sqrt(b*b+L*c*a)+c*np.sqrt(c*c+L*a*b)), P3)
    chk(f"T07 twin lambda={L}", lambda a,b,c: a/np.sqrt(a*a+L*b*c)+b/np.sqrt(b*b+L*c*a)+c/np.sqrt(c*c+L*a*b)-3/math.sqrt(1+L), P3)
expr = (lam+1)*(a_+b_+c_)**3 - 9*(a_**3+b_**3+c_**3+3*lam*a_*b_*c_)
symsum = a_**2*b_+a_**2*c_+b_**2*a_+b_**2*c_+c_**2*a_+c_**2*b_
ident("T07 polynomial form", expr - ((lam-8)*(a_**3+b_**3+c_**3)+3*(1+lam)*symsum-(21*lam-6)*a_*b_*c_))
ident("T07 AM-GM coefficient", sp.expand(3*(lam-8)+18*(1+lam)-21*lam+6))
ident("T07 weighted mean", sp.expand(a_*(a_**2+lam*b_*c_)+b_*(b_**2+lam*c_*a_)+c_*(c_**2+lam*a_*b_)) - (a_**3+b_**3+c_**3+3*lam*a_*b_*c_))
for L in [1, 4, 7.5]:
    e = 1e-8; v = math.sqrt(1+L*e*e) + 2*e*math.sqrt(e*e+L*e)
    true(f"T07 fails lambda={L}", v > math.sqrt((1+L)/9)*(1+2*e)**2, f"{v:.4f} > {math.sqrt((1+L)/9):.4f}")
# T08
chk("T08 prod cos(A/2)", lambda A,B,C: 3*sq3/8 - np.cos(A/2)*np.cos(B/2)*np.cos(C/2), A)
ident("T08 (ln cos)''", sp.diff(sp.log(sp.cos(x)), x, 2) + 1/sp.cos(x)**2)
close("T08 equality", math.cos(math.pi/6)**3, 3*sq3/8)
chk("T08 variation prod sin(A/2)", lambda A,B,C: 1/8 - np.sin(A/2)*np.sin(B/2)*np.sin(C/2), A)
for n in [4,5,7]:
    Y = rng.dirichlet(np.ones(n), N//4) * (n-2)*math.pi
    Y = Y[(Y < math.pi).all(1)]
    chk(f"T08 n-gon n={n}", lambda *c: math.cos((n-2)*math.pi/(2*n))**n - np.prod([np.cos(ci/2) for ci in c], 0), Y)
# T09
chk("T09 sum csc", lambda A,B,C: 1/np.sin(A)+1/np.sin(B)+1/np.sin(C)-2*sq3, A)
ident("T09 csc''", sp.diff(1/sp.sin(x), x, 2) - (1/sp.sin(x))*(1/sp.sin(x)**2+sp.cot(x)**2))
# T10
Q = pos3(); xx, yy, zz = Q.T; sc = np.sqrt(xx*yy+yy*zz+zz*xx); Q = Q/sc[:,None]
chk("T10 sum sqrt(1+1/x^2)", lambda x,y,z: np.sqrt(1+1/x**2)+np.sqrt(1+1/y**2)+np.sqrt(1+1/z**2)-6, Q)
close("T10 equality", 3*math.sqrt(1+3), 6)
# T11
chk("T11 acute sum sec", lambda A,B,C: 1/np.cos(A)+1/np.cos(B)+1/np.cos(C)-6, Aac)
ident("T11 sec''", sp.diff(1/sp.cos(x), x, 2) - (1/sp.cos(x))*(sp.tan(x)**2+1/sp.cos(x)**2))
v = 2/math.cos(math.pi/8) + 1/math.cos(3*math.pi/4)
true("T11 obtuse counterexample", v < 6, f"{v:.4f}")
# T12
chk("T12 sum a/(a^2+1) <= 9/10", lambda a,b,c: 0.9 - (a/(a*a+1)+b/(b*b+1)+c/(c*c+1)), S1)
ident("T12 f''", sp.diff(x/(x**2+1), x, 2) - 2*x*(x**2-3)/(x**2+1)**3)
y = sp.symbols('y', real=True)
ident("T12 tangent identity", (36*y+3)/50 - y/(y**2+1) - (3*y-1)**2*(4*y+3)/(50*(y**2+1)))
W = rng.uniform(-0.75, 2.5, (N, 2)); W = np.column_stack([W, 1-W.sum(1)]); W = W[W[:,2] >= -0.75]
chk("T12 variation a>=-3/4", lambda a,b,c: 0.9 - (a/(a*a+1)+b/(b*b+1)+c/(c*c+1)), W)
chk("T12 variation sum 3: <= 3/2", lambda a,b,c: 1.5 - (a/(a*a+1)+b/(b*b+1)+c/(c*c+1)), S3)
# T13
L = rng.uniform(0.6, 1.8, (N, 2)); L = np.column_stack([L, 3-L.sum(1)]); L = L[L[:,2] >= 0.6]
chk("T13 a,b,c>=3/5", lambda a,b,c: 1/(1+a*a)+1/(1+b*b)+1/(1+c*c)-1.5, L)
ident("T13 f''", sp.diff(1/(1+x**2), x, 2) - (6*x**2-2)/(1+x**2)**3)
true("T13 3/5 > 1/sqrt3", 0.36 > 1/3)
# T14
chk("T14 prod(1+a^2)>=1000/729", lambda a,b,c: (1+a*a)*(1+b*b)*(1+c*c)-1000/729, S1)
ident("T14 f''", sp.diff(sp.log(1+x**2), x, 2) - 2*(1-x**2)/(1+x**2)**2)
# T15
T = triangles()
for kk in [1, 1.5, 2, 3]:
    chk(f"T15 k={kk}", lambda a,b,c: a**kk/(b+c-a)+b**kk/(c+a-b)+c**kk/(a+b-c)-3*((a+b+c)/3)**(kk-1), T)
for kk in [1, 2, 3, sp.Rational(3,2)]:
    fx = x**kk/(3-2*x)
    vals = [float(sp.diff(fx, x, 2).subs(x, s)) for s in np.linspace(0.01, 1.49, 60)]
    true(f"T15 f''>0 on (0,3/2) k={kk}", min(vals) > 0)
# T16
chk("T16 sum sin2A", lambda A,B,C: 3*sq3/2 - (np.sin(2*A)+np.sin(2*B)+np.sin(2*C)), A)
ident("T16 g = 8 s c^3", (2*sp.sin(x)*(1+sp.cos(x))).rewrite(sp.cos) - 8*sp.sin(x/2)*sp.cos(x/2)**3)
close("T16 max of s c^3", (0.5)*(sq3/2)**3, 3*sq3/16)
tt = 0.95*math.pi
true("T16 tangent fails near pi", math.sin(2*tt) > sq3/2 - (tt - math.pi/3))
Cs = np.linspace(0.01, math.pi-0.01, 2000)
true("T16 one-variable g(C)<=3sqrt3/2", (2*np.sin(Cs)+np.sin(2*Cs)).max() <= 3*sq3/2 + 1e-12)
chk("T16 variation cot", lambda A,B,C: 1/np.tan(A)+1/np.tan(B)+1/np.tan(C)-sq3, A)
ident("T16 cot step", 2*t+(1-t**2)/(2*t) - (3*t**2+1)/(2*t))
# T17
chk("T17 disguised sin2A", lambda x,y,z: 3*sq3/8 - sum(w*(1-w*w)/(1+w*w)**2 for w in (x,y,z)), Q)
ident("T17 identity", (sp.sin(2*x)/4 - sp.tan(x/2)*(1-sp.tan(x/2)**2)/(1+sp.tan(x/2)**2)**2).rewrite(sp.tan))
# T18
chk("T18 prod(1/x-x) >= (8/3)^3", lambda x,y,z: (1/x-x)*(1/y-y)*(1/z-z)-(8/3)**3, S1)
ident("T18 g''", sp.diff(sp.log((1-x**2)/x), x, 2) - (1-4*x**2-x**4)/(x**2*(1-x**2)**2))
close("T18 inflection", math.sqrt(math.sqrt(5)-2), 0.48586827, 1e-6)
ident("T18 two-variable product", ((1/x-x)*(1/(1-x)-(1-x))) - (2+x*(1-x)))
true("T18 two-variable reversed", (1/0.3-0.3)*(1/0.7-0.7) < 2.25)
ident("T18 factor", 1/x-x - (1-x)*(1+x)/x)
close("T18 constant", 8*64/27, (8/3)**3)
chk("T18 step (x+y)(y+z)(z+x)^2/xyz >= 64/27", lambda x,y,z: ((x+y)*(y+z)*(z+x))**2/(x*y*z)-64/27, S1)
# T19
chk("T19 sum sqrt(a/(b+c)) >= 2", lambda a,b,c: np.sqrt(a/(b+c))+np.sqrt(b/(c+a))+np.sqrt(c/(a+b))-2, P3)
v = 2*math.sqrt(100/101) + math.sqrt(1/200)
true("T19 Jensen guess false", v < 3/math.sqrt(2), f"{v:.4f} < {3/math.sqrt(2):.4f}")
e = 1e-10; close("T19 limit 2", 2/math.sqrt(1+e)+math.sqrt(e/2), 2, 1e-4)
fj = sp.sqrt(x/(1-x))
ident("T19 f''", sp.diff(fj, x, 2) - (4*x-1)*fj/(4*x**2*(1-x)**2))
# T20
chk("T20 sum a^a >= 3", lambda a,b,c: a**a+b**b+c**c-3, S3)
ident("T20 (x^x)''", sp.diff(x**x, x, 2) - x**x*((1+sp.log(x))**2+1/x))
# T21
chk("T21 a ln(2a/(b+c)) sum >= 0", lambda a,b,c: a*np.log(2*a/(b+c))+b*np.log(2*b/(c+a))+c*np.log(2*c/(a+b)), P3)

# Olympiad problems
X = np.exp(rng.uniform(0, 4, (N//2, 4))); X[:N//10] = 1 + 1e-6*rng.random((N//10, 4))
chk("O1 ISL1998 A2 (n=4)", lambda *c: sum(1/(1+ci) for ci in c) - 4/(1+np.prod(c, 0)**0.25), X)
X3 = np.exp(rng.uniform(0, 5, (N//2, 3)))
chk("O1 ISL1998 A2 (n=3)", lambda *c: sum(1/(1+ci) for ci in c) - 3/(1+np.prod(c, 0)**(1/3)), X3)
ident("O1 f''", sp.diff(1/(1+sp.exp(t)), t, 2) - sp.exp(t)*(sp.exp(t)-1)/(1+sp.exp(t))**3)
true("O1 reach needed", 16/17+2/5 < 1.5)
ok = True
for A_ in range(1, 9):
    for B_ in range(1, 9):
        cc = sp.Rational(A_**(A_+1)+B_**(B_+1), A_**A_+B_**B_)
        lhs = cc**A_+cc**B_; rhs = A_**A_+B_**B_
        ok &= (lhs >= rhs) and ((lhs == rhs) == (A_ == B_))
true("O2 USAMO1991 all a,b<=8 (and equality iff a=b)", ok)
ident("O2 tangent sum", (a_**a_ + a_**a_*(t-a_)) + (b_**b_ + b_**b_*(t-b_)) - (a_**a_+b_**b_) - (t*(a_**a_+b_**b_)-(a_**(a_+1)+b_**(b_+1))))
W = nonneg3(); W = np.column_stack([W, pos(2)[:, 0]]); kk = W[:,0]*W[:,1]+W[:,1]*W[:,2]+W[:,2]*W[:,3]+W[:,3]*W[:,0]
W = W/np.sqrt(kk)[:, None]; Sw = W.sum(1, keepdims=True)
chk("O3 ISL1990", lambda w,x,y,z: w**3/(x+y+z)+x**3/(w+y+z)+y**3/(w+x+z)+z**3/(w+x+y)-1/3, W)
ident("O3 constraint factor", a_*b_+b_*c_+c_*t+t*a_ - (a_+c_)*(b_+t))
close("O3 equality", 4*(0.125/1.5), 1/3)
for n in [2, 3, 5]:
    Xn = pos(n+1, N//4); Xn = Xn/Xn.sum(1, keepdims=True)
    chk(f"O4 ISL1998 A1 n={n}", lambda *c: np.prod([(1-ci)/ci for ci in c], 0) - n**(n+1), Xn)
finish()
