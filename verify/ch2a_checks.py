"""Verification of every new claim in chapters/ch2a.tex and chapters/ch2-solutions-a.tex
(Chapter 2, first half: induction, known inequalities, calculus, trigonometric substitutions,
quadratics, Ravi, Schur, majorisation)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from vlib import *

a, b, c, x, y, z, t, k = sp.symbols('a b c x y z t k', real=True)
L = np.log
def pos1(N=N): return np.exp(rng.uniform(-9, 9, (N, 1)))

# ---------------------------------------------------------------- Introduction
# c2-diagnose: a+b+c=3, a,b,c>=0: ab+bc+ca-abc <= 9/4; the guess "<= 2" fails at (3/2,3/2,0)
X = norm_sum(nonneg3(), 3)
chk("c2-diagnose q-r<=9/4", lambda a, b, c: 9/4 - (a*b+b*c+c*a - a*b*c), X)
close("c2-diagnose counterexample value", 1.5*1.5, 9/4)
true("c2-diagnose guess 2 fails", 1.5*1.5 > 2)
ident("c2-diagnose two-equal reduction", (t**2 + 2*t*(3-2*t) - t**2*(3-2*t)) - 2*((t-1)**3 + 1))
ident("c2-diagnose 4g(c)", ((3-c)**2*(1-c) + 4*c*(3-c)) - (9 - 3*c + 3*c**2 - c**3))
chk("c2-diagnose c^2-3c+3>0", lambda c: c**2 - 3*c + 3, rng.uniform(-10, 10, (N, 1)))

# ---------------------------------------------------------------- Induction / sums
for n in [1, 2, 3, 10, 100, 1000]:
    H = sum(1/j for j in range(1, n+1))
    true(f"c2-harmonic n={n}", math.log(n+1) < H <= 1 + math.log(n) + 1e-15)
S = np.sum(1/np.sqrt(np.arange(1, 10001)))
true("c2-telescope bounds", 2*(math.sqrt(10001)-1) < S < 2*math.sqrt(10000) - 1, f"S={S:.4f}")
close("c2-telescope floor", math.floor(S), 198)
true("c2-telescope lower bound > 198", 2*(math.sqrt(10001)-1) > 198)
# Weierstrass product inequality
U = rng.uniform(0, 1, (N, 5))
chk("c2-weierstrass n=5", lambda *u: np.prod(1-np.array(u), 0) - (1 - np.sum(u, 0)), U)
chk("c2-weierstrass step", lambda s, u: (1-s)*(1-u) - (1-s-u), rng.uniform(0, 3, (N, 2)) * [1, 0.33])
# e2-a01: prod(1+x_i) >= 1 + sum x_i
chk("E2.a01", lambda *u: np.prod(1+np.array(u), 0) - (1 + np.sum(u, 0)), pos(5))
# e2-a02: n! <= ((n+1)/2)^n
for n in range(1, 40):
    true(f"E2.a02 n={n}", math.factorial(n) <= ((n+1)/2)**n + 1e-9)
# e2-a03: sum 1/k^2 <= 7/4 - 1/n for n>=2, equality at n=2
for n in range(2, 3000, 37):
    true(f"E2.a03 n={n}", sum(1/j**2 for j in range(1, n+1)) <= 7/4 - 1/n + 1e-15)
close("E2.a03 equality n=2", 1 + 1/4, 7/4 - 1/2)
# e2-a04: ln n! >= n ln n - n + 1
for n in range(1, 300, 7):
    true(f"E2.a04 n={n}", math.lgamma(n+1) >= n*math.log(n) - n + 1 - 1e-12)
ident("E2.a04 integral of ln", sp.integrate(sp.log(x), (x, 1, k)) - (k*sp.log(k) - k + 1))
# e2-a05: floor of sum_{k<=10^6} k^(-1/3) = 14999 (trapezoid lower bound, integral upper bound)
S3 = np.sum(np.arange(1, 10**6+1, dtype=float)**(-1/3))
lo = 1.5*(10**4 - 1) + 0.5*(1 + 0.01); hi = 1 + 1.5*(10**4 - 1)
true("E2.a05 bounds", 14999 < lo < S3 < hi < 15000, f"{lo:.4f} < {S3:.4f} < {hi:.4f}")
close("E2.a05 floor", math.floor(S3), 14999)
true("E2.a05 k^(-1/3) convex", float(sp.diff(x**sp.Rational(-1, 3), x, 2).subs(x, 2)) > 0)
# e2-a06: 7/12 <= sum_{k=1}^n 1/(n+k) < ln 2 for n>=2
for n in range(2, 2000, 13):
    s = sum(1/(n+j) for j in range(1, n+1))
    true(f"E2.a06 n={n}", 7/12 - 1e-15 <= s < math.log(2))
ident("E2.a06 increment", (1/(2*k+1) + 1/(2*k+2) - 1/(k+1)) - (1/(2*k+1) - 1/(2*k+2)))

# ---------------------------------------------------------------- Known inequalities
chk("c2-addterm a^3/b+ab>=2a^2", lambda a, b: a**3/b + a*b - 2*a*a, pos(2))
chk("c2-addterm full", lambda a, b, c: a**3/b + b**3/c + c**3/a - (a*b+b*c+c*a), pos3())
chk("c2-weighted a^3+b^3+c^3>=a^2b+b^2c+c^2a", lambda a, b, c: a**3+b**3+c**3 - (a*a*b+b*b*c+c*c*a), pos3())
chk("c2-weighted 2a^3+b^3>=3a^2b", lambda a, b: 2*a**3 + b**3 - 3*a*a*b, pos(2))
X1 = norm_prod(pos3())
chk("c2-imo95", lambda a, b, c: 1/(a**3*(b+c)) + 1/(b**3*(c+a)) + 1/(c**3*(a+b)) - 1.5, X1)
ident("c2-imo95 term", (1/(a**3*(b+c))).subs({a: 1/x, b: 1/y, c: 1/z}).subs(x, 1/(y*z)) - ((1/(y*z))**2/(y+z)))
chk("E2.a07", lambda a, b, c: (a+b)*(b+c)*(c+a) - 8/9*(a+b+c)*(a*b+b*c+c*a), pos3())
ident("E2.a07 pq-r", (a+b)*(b+c)*(c+a) - ((a+b+c)*(a*b+b*c+c*a) - a*b*c))
chk("E2.a08", lambda a, b, c: a**3/b**2 + b**3/c**2 + c**3/a**2 - (a*a/b + b*b/c + c*c/a), pos3())
chk("E2.a08 step a^3/b^2+a>=2a^2/b", lambda a, b: a**3/b**2 + a - 2*a*a/b, pos(2))
chk("E2.a08 step S>=a+b+c", lambda a, b, c: a*a/b + b*b/c + c*c/a - (a+b+c), pos3())
chk("E2.a09", lambda x: 2 - x**2*(2-x)**2*(x**2+(2-x)**2), rng.uniform(0, 2, (N, 1)))
ident("E2.a09 factor", 2 - (4*t**2 - 2*t**3) - 2*(t-1)*(t**2-t-1))
chk("E2.a10 (x^2+1)/(x+1)>=(x+1)/2", lambda x: (x*x+1)/(x+1) - (x+1)/2, pos1())
ident("E2.a10 gap", 2*(x**2+1) - (x+1)**2 - (x-1)**2)
chk("E2.a10 (log tangent)", lambda x: (x*x+1)/(x+1) - 1 - 0.5*L(x), pos1())
chk("E2.a10 sum", lambda a, b, c: (a*a+1)/(a+1)+(b*b+1)/(b+1)+(c*c+1)/(c+1) - 3, X1)
chk("E2.a11", lambda a, b, c: (a*a+2)*(b*b+2)*(c*c+2) - 9*(a*b+b*c+c*a), pos3())
chk("E2.a12 weighted", lambda a, b, c: (2*a**4+b**4+c**4)/4 - a*a*b*c, pos3())
chk("E2.a12", lambda a, b, c: a**4+b**4+c**4 - a*b*c*(a+b+c), pos3())

# ---------------------------------------------------------------- Calculus
f = 1/(1+x**2)
ident("tlt1 gap factorisation", f - (2-x)/2 - x*(x-1)**2/(2*(1+x**2)))
ident("1/(1+x^2) second derivative", sp.diff(f, x, 2) - (6*x**2-2)/(1+x**2)**3)
close("inflection 1/sqrt3", float(sp.nsolve(sp.diff(f, x, 2), x, 0.6)), 1/math.sqrt(3))
true("tlt1 tangent fails at x=-1/2", float((f - (2-x)/2).subs(x, -0.5)) < 0)
g = 1/(x**2+2)
ident("c2-tlt-fail factorisation", g - (5-2*x)/9 - (x-1)**2*(2*x-1)/(9*(x**2+2)))
close("c2-tlt-fail counterexample", 1/2 + 2/(2.25+2), 33/34)
true("c2-tlt-fail sum < 1", 1/2 + 2/(2.25+2) < 1)
true("c2-tlt-fail other side (3,0,0) > 1", 1/11 + 1/2 + 1/2 > 1)
chk("c2-logtan x^2-x>=ln x", lambda x: x*x - x - L(x), pos1())
ident("c2-logtan derivative", sp.diff(x**2 - x - sp.log(x), x) - (2*x+1)*(x-1)/x)
chk("c2-logtan sum", lambda a, b, c: a*a+b*b+c*c - (a+b+c), X1)
h = 1/(x**2+x+1)
true("log tangent fails for 1/(x^2+x+1) at 0.1", float(h.subs(x, 0.1)) < 1/3 - math.log(0.1)/3)
chk("sum 1/(a^2+a+1)>=1 under abc=1 (true)", lambda a, b, c: 1/(a*a+a+1)+1/(b*b+b+1)+1/(c*c+c+1) - 1, X1)
# Lagrange example
Xs = norm_sum(pos3(), 1)
chk("c2-lagrange xy^2z^3<=1/432", lambda x, y, z: 1/432 - x*y*y*z**3, Xs)
close("c2-lagrange value", (1/6)*(1/3)**2*(1/2)**3, 1/432)
close("c2-lagrange AM-GM constant", 4*27/6**6, 1/432)
# E2.a13 - a19
chk("E2.a13 ln x<=x/e", lambda x: x/math.e - L(x), pos1())
chk("E2.a14 sin x>=x-x^3/6", lambda x: np.sin(x) - x + x**3/6, rng.uniform(0, 50, (N, 1)))
ident("E2.a15 factor", h - (2-x)/3 - (x-1)**2*(x+1)/(3*(x**2+x+1)))
chk("E2.a15", lambda a, b, c: 1/(a*a+a+1)+1/(b*b+b+1)+1/(c*c+c+1) - 1, norm_sum(pos3(), 3))
ident("E2.a16 factor", (54-27*x)/50 - f - (3*x-1)**2*(4-3*x)/(50*(1+x**2)))
chk("E2.a16", lambda a, b, c: 27/10 - (1/(1+a*a)+1/(1+b*b)+1/(1+c*c)), Xs)
close("E2.a16 tangent slope", float(sp.diff(f, x).subs(x, sp.Rational(1, 3))), -27/50)
close("E2.a17 counterexample (-1,2,2)", 1/2 + 2/5, 0.9)
true("E2.a17 0.9 < 3/2", 0.9 < 1.5)
chk("E2.a18 xyz<=4/3", lambda x, y, z: 4/3 - x*y*z, norm_sum(pos3(), 6) * [1, 0.5, 1/3])
close("E2.a18 value", 2*1*(2/3), 4/3)
chk("E2.a19 (sin x/x)^3 > cos x", lambda x: (np.sin(x)/x)**3 - np.cos(x), rng.uniform(1e-4, math.pi/2, (N, 1)))
u = sp.symbols('u', positive=True)
ident("E2.a19 derivative factor", u + (1-u**3)/(3*u**2) - 1 - (u-1)**2*(2*u+1)/(3*u**2))
# full derivative check of g(x)=sin x cos^(-1/3) x - x
gd = sp.diff(sp.sin(x)*sp.cos(x)**sp.Rational(-1, 3) - x, x)
vals = [float(gd.subs(x, v)) - float(((u-1)**2*(2*u+1)/(3*u**2)).subs(u, math.cos(v)**(2/3))) for v in np.linspace(0.05, 1.5, 30)]
true("E2.a19 derivative matches", max(abs(np.array(vals))) < 1e-9)

# ---------------------------------------------------------------- Trigonometric substitutions
A3 = triangle_angles(); Aa = triangle_angles(acute=True)
true("tan identity (acute)", np.abs(np.tan(Aa).sum(1) - np.prod(np.tan(Aa), 1)).max() / np.abs(np.prod(np.tan(Aa), 1)).max() < 1e-9)
H = np.tan(A3/2)
true("tan half identity", np.abs(H[:, 0]*H[:, 1]+H[:, 1]*H[:, 2]+H[:, 2]*H[:, 0] - 1).max() < 1e-9)
C3 = np.cos(A3)
true("cos identity", np.abs((C3**2).sum(1) + 2*np.prod(C3, 1) - 1).max() < 1e-9)
# derivation of (3): z = -xy + sqrt((1-x^2)(1-y^2))
X2 = rng.uniform(0, 1, (N, 2)); xx, yy = X2.T; zz = -xx*yy + np.sqrt((1-xx**2)*(1-yy**2))
true("cos-sub root satisfies constraint", np.abs(xx**2+yy**2+zz**2+2*xx*yy*zz - 1).max() < 1e-9)
true("cos-sub root = cos C", np.abs(zz - np.cos(math.pi - np.arccos(xx) - np.arccos(yy))).max() < 1e-9)
# tan(A/2) unit circle parametrisation
ident("half-angle circle", ((1-t**2)/(1+t**2))**2 + (2*t/(1+t**2))**2 - 1)
# Examples
def from_q1(X):
    Y = X / np.sqrt((X[:, 0]*X[:, 1]+X[:, 1]*X[:, 2]+X[:, 2]*X[:, 0]))[:, None]; return Y
Q1 = from_q1(pos3())
chk("c2-tanhalf sum 1/(1+x^2)<=9/4", lambda x, y, z: 9/4 - (1/(1+x*x)+1/(1+y*y)+1/(1+z*z)), Q1)
close("c2-tanhalf equality", 3/(1+1/3), 9/4)
ident("1/(1+tan^2(A/2)) = (1+cos A)/2", (1/(1+sp.tan(t/2)**2) - (1+sp.cos(t))/2).rewrite(sp.exp))
CA = np.cos(Aa)
chk("c2-cos-xyz xyz<=1/8", lambda x, y, z: 1/8 - x*y*z, CA)
chk("c2-real-tan upper", lambda x, y: 0.5 - (x+y)*(1-x*y)/((1+x*x)*(1+y*y)), reals(2))
chk("c2-real-tan lower", lambda x, y: (x+y)*(1-x*y)/((1+x*x)*(1+y*y)) + 0.5, reals(2))
close("c2-real-tan equality (1,0)", (1)*(1)/(2*1), 0.5)
al, be = sp.symbols('alpha beta', real=True)
e = ((sp.tan(al)+sp.tan(be))*(1-sp.tan(al)*sp.tan(be))/((1+sp.tan(al)**2)*(1+sp.tan(be)**2)) - sp.sin(2*(al+be))/2)
true("c2-real-tan identity", max(abs(float(e.subs({al: p, be: q}))) for p, q in rng.uniform(-1.5, 1.5, (40, 2))) < 1e-12)
# exercises
def from_p_eq_r(X):
    # scale (x,y,z) -> s(x,y,z) so that s(x+y+z) = s^3 xyz
    s = np.sqrt(X.sum(1) / np.prod(X, 1)); return X * s[:, None]
PR = from_p_eq_r(pos3())
chk("E2.a20 xy+yz+zx>=9", lambda x, y, z: x*y+y*z+z*x - 9, PR)
chk("E2.a20 r>=3sqrt3", lambda x, y, z: x*y*z - 3*math.sqrt(3), PR)
chk("E2.a22 xy+yz+zx<=3/4", lambda x, y, z: 3/4 - (x*y+y*z+z*x), CA)
ident("E2.a23 identity", (1+a**2)*(1+b**2)*(1+c**2) - (a*b+b*c+c*a-1)**2 - (a+b+c-a*b*c)**2)
chk("E2.a23", lambda a, b, c: (a*a+1)*(b*b+1)*(c*c+1) - (a*b+b*c+c*a-1)**2, reals(3))
chk("E2.a24 sum cos^2>=3/4", lambda A, B, C: np.cos(A)**2+np.cos(B)**2+np.cos(C)**2 - 3/4, Aa)
chk("E2.a24 via x", lambda x, y, z: 1/(1+x*x)+1/(1+y*y)+1/(1+z*z) - 3/4, PR)

# ---------------------------------------------------------------- Quadratics
chk("c2-range2 upper", lambda x: 1.5 - (x*x+x+1)/(x*x+1), reals(1))
chk("c2-range2 lower", lambda x: (x*x+x+1)/(x*x+1) - 0.5, reals(1))
close("c2-range2 at x=1", 3/2, 3/2); close("c2-range2 at x=-1", (1-1+1)/2, 0.5)
chk("c2-cs-disc Cauchy-Schwarz n=4", lambda a1, a2, a3, a4, b1, b2, b3, b4:
    (a1*a1+a2*a2+a3*a3+a4*a4)*(b1*b1+b2*b2+b3*b3+b4*b4) - (a1*b1+a2*b2+a3*b3+a4*b4)**2, reals(8))
chk("E2.a25 upper", lambda x: 3 - (x*x-x+1)/(x*x+x+1), reals(1))
chk("E2.a25 lower", lambda x: (x*x-x+1)/(x*x+x+1) - 1/3, reals(1))
ident("E2.a25 disc", (t+1)**2 - 4*(t-1)**2 - (3-t)*(3*t-1))
chk("E2.a26", lambda a, b, c, d, e: a*a+b*b+c*c+d*d+e*e - a*(b+c+d+e), reals(5))
ident("E2.a27 disc", (6-a)**2 - 4*(a-3)**2 - (12-3*a)*a)
# E2.a27 equality points satisfy constraints
true("E2.a27 endpoints", (0+3+3 == 6 and 0*3+3*3+3*0 == 9) and (4+1+1 == 6 and 4+1+4 == 9))
chk("E2.a28", lambda x, y, z: x*x+y*y+z*z-x*y-y*z-z*x - 0.75*(x-y)**2, reals(3))
def aczel(X):
    a1, a2, a3, b1, b2, b3 = X.T
    return (a1*b1 - a2*b2 - a3*b3)**2 - (a1*a1-a2*a2-a3*a3)*(b1*b1-b2*b2-b3*b3)
Y = reals(6, s=3); Y = Y[(Y[:, 0]**2 > Y[:, 1]**2 + Y[:, 2]**2)]
chk("E2.a29 Aczel", lambda *cols: aczel(np.column_stack(cols)), Y)

# ---------------------------------------------------------------- Ravi
T = triangles()
chk("c2-ravi-ab 2q>sum a^2", lambda a, b, c: 2*(a*b+b*c+c*a) - (a*a+b*b+c*c), T)
ident("c2-ravi-ab identity", (2*((y+z)*(z+x)+(z+x)*(x+y)+(x+y)*(y+z)) - ((y+z)**2+(z+x)**2+(x+y)**2)) - 4*(x*y+y*z+z*x))
ident("Heron in Ravi form", ((y+z)+(z+x)+(x+y))/2*(((z+x)+(x+y)-(y+z))/2)*(((x+y)+(y+z)-(z+x))/2)*(((y+z)+(z+x)-(x+y))/2) - (x+y+z)*x*y*z)
def area(a, b, c):
    s = (a+b+c)/2; return np.sqrt(np.maximum(s*(s-a)*(s-b)*(s-c), 0))
chk("c2-weitz", lambda a, b, c: a*a+b*b+c*c - 4*math.sqrt(3)*area(a, b, c), T)
ident("c2-weitz sum ab", ((y+z)*(z+x)+(z+x)*(x+y)+(x+y)*(y+z)) - ((x+y+z)**2 + (x*y+y*z+z*x)))
chk("c2-imo2000", lambda a, b, c: 1 - (a-1+1/b)*(b-1+1/c)*(c-1+1/a), X1)
ident("c2-imo2000 substitution", ((x/y) - 1 + z/y) - (x - y + z)/y)
ident("Padoa identity check", (y+z)*(z+x)*(x+y) - 8*x*y*z - (x*(y-z)**2 + y*(z-x)**2 + z*(x-y)**2))
# figure data: x=2,y=3,z=1.5
true("Ravi figure coordinates", abs(math.hypot(1.7, math.sqrt(3.5**2-1.7**2)) - 3.5) < 1e-12 and abs(math.hypot(5-1.7, math.sqrt(3.5**2-1.7**2)) - 4.5) < 1e-12)
close("Ravi figure inradius", math.sqrt(1.5*2*3*6.5)/6.5, 1.1766968)
chk("E2.a30 sum a/(b+c)<2", lambda a, b, c: 2 - (a/(b+c)+b/(c+a)+c/(a+b)), T)
chk("E2.a32", lambda a, b, c: np.sqrt(a)+np.sqrt(b)+np.sqrt(c) - np.sqrt(b+c-a) - np.sqrt(c+a-b) - np.sqrt(a+b-c), T)
chk("E2.a32 step", lambda y, z: np.sqrt(y+z) - (np.sqrt(2*y)+np.sqrt(2*z))/2, pos(2))
chk("E2.a33 R>=2r", lambda a, b, c: a*b*c/(4*area(a, b, c)) - 2*area(a, b, c)/((a+b+c)/2), T[np.all(T > 1e-3, 1)])
chk("E2.a31 sqrt sides", lambda a, b, c: np.sqrt(a)+np.sqrt(b) - np.sqrt(c), T)
true("E2.a31 squares fail (2,3,4)", 4 + 9 < 16)
chk("E2.a34", lambda a, b, c: a*L(a)+b*L(b)+c*L(c) - (a*L(b+c-a)+b*L(c+a-b)+c*L(a+b-c)), T)

# ---------------------------------------------------------------- Schur
schur1 = a*(a-b)*(a-c) + b*(b-a)*(b-c) + c*(c-a)*(c-b)
ident("c2-schur-sos SOS form", 2*schur1 - ((b+c-a)*(b-c)**2 + (c+a-b)*(c-a)**2 + (a+b-c)*(a-b)**2))
ident("c2-schur-sos ordered form", schur1 - ((a+b-c)*(a-b)**2 + c*(a-c)*(b-c)))
ident("Schur t=1 pqr", schur1 - ((a+b+c)**3 - 4*(a+b+c)*(a*b+b*c+c*a) + 9*a*b*c))
ident("Schur slice", schur1.subs({a: t, b: t, c: 3-2*t}) - 9*(3-2*t)*(1-t)**2)
chk("Schur t=1", lambda a, b, c: a*(a-b)*(a-c)+b*(b-a)*(b-c)+c*(c-a)*(c-b), nonneg3())
Xn = norm_sum(nonneg3(), 1)
chk("c2-imo84 upper", lambda x, y, z: 7/27 - (x*y+y*z+z*x - 2*x*y*z), Xn)
chk("c2-imo84 pq>=9r", lambda x, y, z: (x+y+z)*(x*y+y*z+z*x) - 9*x*y*z, Xn)
chk("c2-imo84 lower", lambda x, y, z: x*y+y*z+z*x - 2*x*y*z, Xn)
close("c2-imo84 value at centre", 3/9 - 2/27, 7/27)
true("c2-imo84 (1/2,1/2,0) below", 1/4 < 7/27)
ident("E2.a35 Ravi identity", ((1-x)**2+(1-y)**2+(1-z)**2 + 2*(1-x)*(1-y)*(1-z) - (2 - 2*x*y*z)).subs(z, 1-x-y))
T2 = triangles(); T2 = T2 * (2 / T2.sum(1, keepdims=True))
chk("E2.a35 lower 52/27", lambda a, b, c: a*a+b*b+c*c+2*a*b*c - 52/27, T2)
chk("E2.a35 upper <2", lambda a, b, c: 2 - (a*a+b*b+c*c+2*a*b*c), T2, tol=0)
close("E2.a35 equilateral value", 3*(2/3)**2 + 2*(2/3)**3, 52/27)
ident("E2.a36 Padoa = Schur", a*b*c - (a+b-c)*(b+c-a)*(c+a-b) - schur1)
X3 = norm_sum(nonneg3(), 3)
chk("E2.a37", lambda a, b, c: a*a+b*b+c*c+4*a*b*c - 13/27, Xn)
close("E2.a37 value at centre", 3/9 + 4/27, 13/27)
true("E2.a37 (1/2,1/2,0) above", 1/2 > 13/27)
close("E2.a38 counterexample", float(schur1.subs({a: -1, b: 0, c: 0})), -1)
chk("E2.a39", lambda a, b, c: a*a+b*b+c*c+9*a*b*c - 2*(a*b+b*c+c*a), Xn)
close("E2.a39 equality (1/2,1/2,0)", 0.5, 2*0.25)
chk("E2.a40 k=9/4", lambda a, b, c: 0.25 - (a*b+b*c+c*a - 9/4*a*b*c), Xn)
true("E2.a40 k<9/4 fails at centre", 1/3 - 2.2/27 > 1/4)
schur2 = a**2*(a-b)*(a-c) + b**2*(b-a)*(b-c) + c**2*(c-a)*(c-b)
ident("Schur t=2 SOS (existing)", 2*schur2 - ((a-b)**2*(a+b-c)**2 + (b-c)**2*(b+c-a)**2 + (c-a)**2*(c+a-b)**2))

# ---------------------------------------------------------------- Majorisation
true("Lorenz figure data", np.all(np.cumsum([5, 3, 1, 1]) >= np.cumsum([3, 3, 2, 2])) and sum([5, 3, 1, 1]) == sum([3, 3, 2, 2]))
Wn = norm_sum(nonneg3(), 1)
chk("c2-maj-simplex sum x^3 <= 1", lambda a, b, c: 1 - (a**3+b**3+c**3), Wn)
chk("c2-maj-simplex sum x^3 >= 1/9", lambda a, b, c: a**3+b**3+c**3 - 1/9, Wn)
Bx = rng.uniform(0, 1, (N, 3)); Bx = Bx[np.abs(Bx.sum(1) - 1.5) < 0.02]; Bx = Bx * (1.5 / Bx.sum(1, keepdims=True)); Bx = Bx[(Bx <= 1).all(1)]
chk("c2-maj-box a^2+b^2+c^2<=5/4", lambda a, b, c: 5/4 - (a*a+b*b+c*c), Bx)
true("c2-maj-box sample size", len(Bx) > 1000, f"{len(Bx)} samples")
close("c2-maj-box value", 1 + 0.25, 1.25)
true("E2.a41 incomparable", (4 > 3) and (5 < 6))
close("E2.a41 t^3", 64 + 1 + 1 - (27 + 27 + 0), 12)
close("E2.a41 max(t-3/2,0)", 2.5 - 3, -0.5)
Bx2 = rng.uniform(0, 2, (N, 3)); Bx2 = Bx2 * (3 / Bx2.sum(1, keepdims=True)); Bx2 = Bx2[(Bx2 <= 2).all(1)]
chk("E2.a43 a^2+b^2+c^2<=5 on [0,2]", lambda a, b, c: 5 - (a*a+b*b+c*c), Bx2)
chk("E2.a42", lambda a, b, c: 1 - (a**4+b**4+c**4), Wn)
# E2.a45: products ordered -> sums ordered
P = np.sort(pos3(), 1)[:, ::-1]; Q = np.sort(pos3(), 1)[:, ::-1]
ok = (P[:, 0] >= Q[:, 0]) & (P[:, 0]*P[:, 1] >= Q[:, 0]*Q[:, 1]) & (np.prod(P, 1) >= np.prod(Q, 1))
true("E2.a45 sample size", ok.sum() > 1000, f"{ok.sum()} samples")
chk("E2.a45", lambda d: d, (P[ok].sum(1) - Q[ok].sum(1))[:, None])

ident("E2.a28 completed square", x**2+y**2+z**2-x*y-y*z-z*x - sp.Rational(3, 4)*(x-y)**2 - (z-(x+y)/2)**2)
ident("E2.a36 expansion", (a+b-c)*(b+c-a)*(c+a-b) - (-(a**3+b**3+c**3) + (a**2*b+a**2*c+b**2*a+b**2*c+c**2*a+c**2*b) - 2*a*b*c))
ident("E2.a37 Schur step", 1 - 2*t + 4*(4*t-1)/9 - (5-2*t)/9)
close("E2.a37 bound at q=1/3", (5-2/3)/9, 13/27)
ident("E2.a23 complex product", sp.expand((1+sp.I*a)*(1+sp.I*b)*(1+sp.I*c)) - ((1-(a*b+b*c+c*a)) + sp.I*(a+b+c-a*b*c)))
ident("E2.a21 tan(A/2+B/2)=cot(C/2) form", sp.expand_trig(sp.tan(x/2+y/2)).subs(1, 1) - (sp.tan(x/2)+sp.tan(y/2))/(1-sp.tan(x/2)*sp.tan(y/2)))
close("E2.a16 sum of tangents", (54*3 - 27*1)/50, 27/10)
ident("E2.a19 g' symbolic", sp.diff(sp.sin(x)*sp.cos(x)**sp.Rational(-1, 3), x) - (sp.cos(x)**sp.Rational(2, 3) + sp.sin(x)**2*sp.cos(x)**sp.Rational(-4, 3)/3))
close("E2.a20 r=3sqrt3 at sqrt3", math.sqrt(3)**3, 3*math.sqrt(3))
# E2.a44 weak majorisation with convex increasing f
P = np.sort(rng.uniform(-3, 3, (N, 3)), 1)[:, ::-1]; Q = np.sort(rng.uniform(-3, 3, (N, 3)), 1)[:, ::-1]
okw = np.all(np.cumsum(P, 1) >= np.cumsum(Q, 1), 1)
for nm, fn in [("exp", np.exp), ("relu^2", lambda t: np.maximum(t, 0)**2), ("relu", lambda t: np.maximum(t, 0))]:
    chk(f"E2.a44 weak maj f={nm}", lambda d: d, (fn(P[okw]).sum(1) - fn(Q[okw]).sum(1))[:, None])
true("E2.a44 sample size", okw.sum() > 1000, f"{okw.sum()} samples")

# ---------------------------------------------------------------- Revision pass (2026-12-21)
true("c2-tlt-fail exact point (1/10,29/20,29/20) sums to 3", abs(0.1 + 2*29/20 - 3) < 1e-12)
close("c2-tlt-fail exact point value", 1/(0.01+2) + 2/((29/20)**2+2), 36100/36649)
true("c2-tlt-fail exact point < 1", 36100 < 36649)
fU = (a+3)**2/(2*a**2+(3-a)**2)
ident("usamo03 tangent gap", (4*a+4)/3 - fU - (a-1)**2*(4*a+3)/(3*(a**2-2*a+3)))
close("usamo03 f'(1)", float(sp.diff(fU, a).subs(a, 1)), 4/3)
chk("usamo03", lambda a, b, c: 8 - sum((2*u+v+w)**2/(2*u*u+(v+w)**2) for u, v, w in [(a, b, c), (b, c, a), (c, a, b)]), pos3())
ident("apmo04 step", (a**2+2)*(b**2+2) - 3*(a**2+b**2+1) - (a**2-1)*(b**2-1))
chk("apmo04 strengthening", lambda a, b, c: (a*a+2)*(b*b+2)*(c*c+2) - 3*(a+b+c)**2, pos3())
ident("E2.08 tangent gap", (36*x+3)/50 - x/(1+x**2) - (3*x-1)**2*(4*x+3)/(50*(1+x**2)))
chk("E2.08", lambda a, b, c: 0.9 - (a/(1+a*a)+b/(1+b*b)+c/(1+c*c)), Xs)
pp, qq, rr = a+b+c, a*b+b*c+c*a, a*b*c
ident("Schur t=2 pqr form", schur2 - (pp**4 - 5*pp**2*qq + 4*qq**2 + 6*pp*rr))
ident("E2.17 Ravi identity", ((y+z)**2*(z+x)*((y+z)-(z+x)) + (z+x)**2*(x+y)*((z+x)-(x+y)) + (x+y)**2*(y+z)*((x+y)-(y+z)))
      - 2*(x*y**3 + y*z**3 + z*x**3 - x*y*z*(x+y+z)))
chk("E2.17 IMO 1983", lambda a, b, c: a*a*b*(a-b) + b*b*c*(b-c) + c*c*a*(c-a), T)
chk("E2.05", lambda a, b, c: (a+b)*(b+c)*(c+a) - 4*(a+b+c-1), X1)
ident("E2.05 factor", 9*t**3 - 12*t**2 + 3 - 3*(t-1)*(3*t**2-t-1))
chk("E2.06", lambda a, b, c: (a**3+b**3+c**3)/(a*b*c) + 54*a*b*c/(a+b+c)**3 - 5, pos3())
for n in range(1, 200):
    P2 = math.prod((2*j-1)/(2*j) for j in range(1, n+1))
    true(f"E2.02 n={n}", P2 <= 1/math.sqrt(3*n+1) + 1e-15)
ident("E2.02 step", (2*k+2)**2*(3*k+1) - (2*k+1)**2*(3*k+4) - k)
chk("E2.19", lambda a, b, c: 6*(a**3+b**3+c**3) + 1 - 5*(a*a+b*b+c*c), Xs)
chk("E2.20", lambda a, b, c: a*a+b*b+c*c+2*a*b*c+1 - 2*(a*b+b*c+c*a), pos3())
chk("karamata-pair 1/t", lambda a, b, c: 1/a+1/b+1/c - 2/(a+b) - 2/(b+c) - 2/(c+a), pos3())
chk("karamata-pair t^5", lambda a, b, c: 32*(a**5+b**5+c**5) - ((a+b)**5+(b+c)**5+(c+a)**5), pos3())
ident("c2-imo2000 choice x=1,y=1/a,z=c", (1/a)/c - 1/(a*c))
# second editor's pass
fJ = (3-2*a)**2/(2*a**2-6*a+9)
ident("E2.09 tangent gap", fJ - (sp.Rational(1, 5) - sp.Rational(18, 25)*(a-1)) - 18*(a-1)**2*(2*a+1)/(25*(2*a**2-6*a+9)))
close("E2.09 f'(1)", float(sp.diff(fJ, a).subs(a, 1)), -18/25)
chk("E2.09 Japan 1997", lambda a, b, c: sum((v+w-u)**2/(u*u+(v+w)**2) for u, v, w in [(a, b, c), (b, c, a), (c, a, b)]) - 0.6, pos3())
ident("trigsub sin expansion", sp.expand(sp.expand_trig(sp.sin(al+be+t)) - sp.cos(al)*sp.cos(be)*sp.cos(t)*(sp.tan(al)+sp.tan(be)+sp.tan(t)-sp.tan(al)*sp.tan(be)*sp.tan(t))).rewrite(sp.cos).simplify())
chk("apmo04 C-S step", lambda a, b, c: (a*a+b*b+1)*(1+1+c*c) - (a+b+c)**2, reals(3))

finish()
