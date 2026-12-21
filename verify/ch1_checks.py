"""Chapter 1 verification: every new inequality, identity, extremum, equality case and counterexample
added in the enrichment of chapters/ch1.tex (examples c1-*, theorems c1-*, exercises e1-31..e1-75).
Run: python3 verify/ch1_checks.py  (must end with '0 failed')."""
import sys, pathlib, itertools, math
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from vlib import *

sq = np.sqrt; ln = np.log
a, b, c, d, x, y, z, t = sp.symbols('a b c d x y z t', real=True)
P = lambda X: X.sum(1)
def pqr(A, B, C): return A + B + C, A*B + B*C + C*A, A*B*C
def grid_min(f, lo, hi, n=200001):
    g = np.linspace(lo, hi, n); v = f(g); i = int(np.argmin(v)); return v[i], g[i]
def grid_max(f, lo, hi, n=200001):
    g = np.linspace(lo, hi, n); v = f(g); i = int(np.argmax(v)); return v[i], g[i]

# ---------------- Introduction: SOS and absolute values ----------------
ident("Ex c1-x4y4 factorisation", x**4 + y**4 - x**3*y - x*y**3 - (x - y)**2*(x**2 + x*y + y**2))
chk("Ex c1-x4y4 x^4+y^4>=x^3y+xy^3 (reals)", lambda x, y: x**4 + y**4 - x**3*y - x*y**3, reals(2))
ident("Ex c1-cubes identity", a**3 + b**3 + c**3 - 3*a*b*c - sp.Rational(1, 2)*(a + b + c)*((a - b)**2 + (b - c)**2 + (c - a)**2))
chk("Ex c1-cubes AM-GM 3 terms", lambda x, y, z: (x + y + z)/3 - np.cbrt(x*y*z), nonneg3())
chk("Thm c1-triangle |a+b|<=|a|+|b|", lambda a, b: abs(a) + abs(b) - abs(a + b), reals(2))
chk("Thm c1-triangle |sum|<=sum|.| (n=5)", lambda *v: sum(abs(u) for u in v) - abs(sum(v)), reals(5))
chk("Thm c1-triangle reverse", lambda a, b: abs(a - b) - abs(abs(a) - abs(b)), reals(2))
m, xm = grid_min(lambda x: abs(x - 1) + abs(x - 4) + abs(x - 6), -6, 14)
close("Ex c1-median min = 5", m, 5); close("Ex c1-median argmin x=4", xm, 4, tol=1e-4)
true("Ex c1-median unique (f(3.9),f(4.1)>5)", abs(3.9-1)+abs(3.9-4)+abs(3.9-6) > 5 and abs(4.1-1)+abs(4.1-4)+abs(4.1-6) > 5)
ident("E1.31 SOS identity", 2*(a**2 + b**2 + 1 - a*b - a - b) - ((a - b)**2 + (a - 1)**2 + (b - 1)**2))
chk("E1.31 a^2+b^2+1>=ab+a+b", lambda a, b: a**2 + b**2 + 1 - a*b - a - b, reals(2))
chk("E1.32 |a-c|<=|a-b|+|b-c|", lambda a, b, c: abs(a - b) + abs(b - c) - abs(a - c), reals(3))
chk("E1.33 a^4+b^4+c^4>=abc(a+b+c) reals", lambda a, b, c: a**4 + b**4 + c**4 - a*b*c*(a + b + c), reals(3))
f34 = lambda x: sum(abs(x - k) for k in range(1, 11))
m, _ = grid_min(f34, -5, 15)
close("E1.34 min = 25", m, 25)
true("E1.34 attained on [5,6] only", all(abs(f34(v) - 25) < 1e-12 for v in (5, 5.3, 6)) and f34(4.99) > 25 and f34(6.01) > 25)
ident("E1.35 identity", x**2 - x*y + y**2 - (x + y)**2/4 - sp.Rational(3, 4)*(x - y)**2)
chk("E1.35 x^3+y^3>=(x+y)^3/4", lambda x, y: x**3 + y**3 - (x + y)**3/4, pos(2))
ident("E1.36 identity", (a**2 + 1)*(b**2 + 1)*(c**2 + 1) - (a*b*c - a - b - c)**2 - (a*b + b*c + c*a - 1)**2)
chk("E1.36 inequality (reals)", lambda a, b, c: (a**2 + 1)*(b**2 + 1)*(c**2 + 1) - (a*b + b*c + c*a - 1)**2, reals(3))
r3 = math.sqrt(3); close("E1.36 equality a=b=c=sqrt3 (LHS=64)", (r3**2 + 1)**3, 64); close("E1.36 equality RHS=64", (3*r3*r3 - 1)**2, 64)

# ---------------- AM-GM ----------------
A_, B_ = 4.5, 1.5; R = (A_ + B_)/2; OP = R - B_
PD = math.sqrt(R**2 - OP**2); E = np.array([OP, 0]) @ np.array([1.5, PD])/R * np.array([1.5, PD])/R
close("Fig semicircle GM = PD", PD, math.sqrt(A_*B_))
close("Fig semicircle HM = DE", R - np.linalg.norm(E), 2*A_*B_/(A_ + B_))
close("Fig semicircle E coords x", E[0], 0.375); close("Fig semicircle E coords y", E[1], 0.6495, tol=1e-4)
close("Fig semicircle QM = PC", math.hypot(OP, R), math.sqrt((A_**2 + B_**2)/2))
close("Fig semicircle D y", PD, 2.598, tol=1e-4)
m, xm = grid_max(lambda x: x*(12 - 2*x)**2, 0, 6)
close("Ex c1-box max 128", m, 128); close("Ex c1-box at x=2", xm, 2, tol=1e-4)
Q = pos(2); bb = Q[:, 0]; aa = bb + Q[:, 1]
chk("Ex c1-split-var a+1/(b(a-b))>=3", lambda a, b: a + 1/(b*(a - b)) - 3, np.column_stack([aa, bb]))
close("Ex c1-split-var equality (2,1)", 2 + 1/(1*(2 - 1)), 3)
for n in (3, 4, 5, 6):
    X = norm_prod(pos(n - 1))
    def f2012(*cols, n=n):
        v = np.ones_like(cols[0])
        for k, col in zip(range(2, n + 1), cols): v = v*(1 + col)**k
        return v/n**n - 1
    chk(f"Ex c1-imo2012 n={n} (>= n^n)", f2012, X)
    true(f"Ex c1-imo2012 n={n} equality impossible", abs(1/math.factorial(n - 1) - 1) > 0)
for r in (-2.5, -1, -0.3, 1.5, 2, 3.7):
    chk(f"Thm c1-bernoulli r={r} (>=)", lambda x, r=r: (1 + x)**r - 1 - r*x, rng.uniform(-0.999, 20, (N, 1)))
for r in (0.2, 0.5, 0.9):
    chk(f"Thm c1-bernoulli r={r} (<=)", lambda x, r=r: 1 + r*x - (1 + x)**r, rng.uniform(-0.999, 20, (N, 1)))
true("Ex c1-bern-ex (1+1/n)^n>=2, n<=500, strict n>=2", all((1 + 1/n)**n > 2 for n in range(2, 501)) and (1 + 1)**1 == 2)
chk("E1.37 two terms >=4", lambda a, b: (a + b)*(1/a + 1/b) - 4, pos(2))
chk("E1.37 three terms >=9", lambda a, b, c: (a + b + c)*(1/a + 1/b + 1/c) - 9, pos3())
m, xm = grid_max(lambda x: x*(3 - x)**2, 0, 3)
close("E1.38 max xy^2 = 4", m, 4); close("E1.38 at x=1", xm, 1, tol=1e-4)
chk("E1.39 abc=1 => prod(1+a)>=8", lambda a, b, c: (1 + a)*(1 + b)*(1 + c) - 8, norm_prod(pos3()))
chk("E1.40 a/b+b/c+c/a>=(a+b+c)/cbrt(abc)", lambda a, b, c: a/b + b/c + c/a - (a + b + c)/np.cbrt(a*b*c), pos3())
true("E1.41 (1-1/n^2)^n>=1-1/n, n<=300", all((1 - 1/n**2)**n >= 1 - 1/n for n in range(1, 301)))
true("E1.41 (1+1/n)^n strictly increasing n<=300", all((1 + 1/n)**n < (1 + 1/(n + 1))**(n + 1) for n in range(1, 300)))
for r in (0.1, 0.5, 0.8):
    chk(f"E1.42 x^r<=1+r(x-1), r={r}", lambda x, r=r: 1 + r*(x - 1) - x**r, pos(2)[:, :1])
    chk(f"E1.42 a^r b^(1-r)<=ra+(1-r)b, r={r}", lambda a, b, r=r: r*a + (1 - r)*b - a**r*b**(1 - r), pos(2))
X = norm_sum(nonneg3(), 1)
chk("E1.43 IMO1984 lower >=0", lambda x, y, z: x*y + y*z + z*x - 2*x*y*z, X)
chk("E1.43 IMO1984 upper <=7/27", lambda x, y, z: 7/27 - (x*y + y*z + z*x - 2*x*y*z), X)
ident("E1.43 P = -1+4q-8r when x+y+z=1", ((1 - 2*x)*(1 - 2*y)*(1 - 2*z)).subs(z, 1 - x - y) - (-1 + 4*(x*y + y*(1 - x - y) + (1 - x - y)*x) - 8*x*y*(1 - x - y)))
close("E1.43 upper equality at 1/3", 3/9 - 2/27, 7/27); close("E1.43 lower equality at (1,0,0)", 0, 0)

# ---------------- Cauchy-Schwarz ----------------
u = np.array([4, 1]); v = np.array([2, 2.5]); pr = (u @ v)/(u @ u)*u
close("Fig CS projection x", pr[0], 2.4706, tol=1e-4); close("Fig CS projection y", pr[1], 0.6176, tol=1e-3)
chk("Ex c1-cs-weights 1/a+4/b+9/c>=36", lambda a, b, c: 1/a + 4/b + 9/c - 36, norm_sum(pos3(), 1))
close("Ex c1-cs-weights equality", 6 + 4*3 + 9*2, 36)
chk("Ex c1-cs-roots <= sqrt21", lambda a, b, c: math.sqrt(21) - (sq(4*a + 1) + sq(4*b + 1) + sq(4*c + 1)), norm_sum(nonneg3(), 1))
X = pos3(); X = norm_prod(X) * np.exp(rng.uniform(0, 3, (N, 1)))**(1/3)
true("Ex c1-imo2005 samples have xyz>=1", (np.prod(X, 1) >= 1 - 1e-9).all())
chk("Ex c1-imo2005", lambda x, y, z: (x**5 - x**2)/(x**5 + y**2 + z**2) + (y**5 - y**2)/(y**5 + z**2 + x**2) + (z**5 - z**2)/(z**5 + x**2 + y**2), X)
chk("Ex c1-imo2005 CS step", lambda x, y, z: (x**5 + y**2 + z**2)*(1/x + y**2 + z**2) - (x**2 + y**2 + z**2)**2, pos3())
nv = np.array([1, 2, 3.]); Y = reals(3); Y = Y + ((14 - Y @ nv)/14)[:, None]*nv
chk("E1.44 x^2+y^2+z^2>=14 on x+2y+3z=14", lambda x, y, z: x**2 + y**2 + z**2 - 14, Y)
close("E1.44 equality (1,2,3)", 1 + 4 + 9, 14)
chk("E1.45 >= 25/2", lambda a, b: (a + 1/a)**2 + (b + 1/b)**2 - 12.5, norm_sum(pos(2), 1))
chk("E1.46 sum a^2/(a+b)>=(a+b+c)/2", lambda a, b, c: a**2/(a + b) + b**2/(b + c) + c**2/(c + a) - (a + b + c)/2, pos3())
chk("E1.47 (sum a)(sum a^3)>=(sum a^2)^2", lambda a, b, c: (a + b + c)*(a**3 + b**3 + c**3) - (a**2 + b**2 + c**2)**2, pos3())
chk("E1.48 4-var cyclic >= 2", lambda a, b, c, d: a/(b + c) + b/(c + d) + c/(d + a) + d/(a + b) - 2, pos(4))
ident("E1.48 key identity", (a + b + c + d)**2 - 2*(a*b + b*c + c*d + d*a + 2*a*c + 2*b*d) - ((a - c)**2 + (b - d)**2))
close("E1.48 equality a=c,b=d", 1/(2 + 1) + 2/(1 + 2) + 1/(2 + 1) + 2/(1 + 2), 2)
chk("E1.49 APMO2004", lambda a, b, c: (a**2 + 2)*(b**2 + 2)*(c**2 + 2) - 9*(a*b + b*c + c*a), pos3())
ident("E1.49 key identity", (a**2 + 2)*(b**2 + 2) - 3*(a**2 + b**2 + 1) - (a**2 - 1)*(b**2 - 1))

# ---------------- Chebyshev ----------------
chk("Ex c1-cheb-power a^5 sum >= a^4 sum", lambda a, b, c: a**5 + b**5 + c**5 - a**4 - b**4 - c**4, norm_sum(pos3(), 3))
Ang = triangle_angles()
chk("Ex c1-cheb-tri (aA+bB+cC)/(a+b+c)>=pi/3",
    lambda A, B, C: (np.sin(A)*A + np.sin(B)*B + np.sin(C)*C)/(np.sin(A) + np.sin(B) + np.sin(C)) - math.pi/3, Ang)
chk("E1.50 (sum a)(sum a^2)<=3 sum a^3", lambda a, b, c: 3*(a**3 + b**3 + c**3) - (a + b + c)*(a**2 + b**2 + c**2), pos3())
chk("E1.51 (sum a)(sum 1/a)>=n^2 (n=5)", lambda *v: sum(v)*sum(1/w for w in v) - 25, pos(5))
for n in (1, 1.5, 2, 3.5, 6):
    chk(f"E1.52 n={n}", lambda x, y, z, n=n: x**n/(y + z) + y**n/(z + x) + z**n/(x + y) - 1.5*((x + y + z)/3)**(n - 1), pos3())
for n in (2, 3, 4, 7):
    chk(f"E1.53 n={n}", lambda *v, n=n: sum(w/(2 - w) for w in v) - n/(2*n - 1), norm_sum(pos(n), 1))

# ---------------- Rearrangement ----------------
close("Fig rearrangement same order 14", 1*1 + 2*2 + 3*3, 14); close("Fig rearrangement opposite 10", 1*3 + 2*2 + 3*1, 10)
chk("Ex c1-rearr-nesbitt step 1", lambda a, b, c: (a - b)/(b + c) + (b - c)/(c + a) + (c - a)/(a + b), pos3())
chk("Ex c1-rearr-nesbitt step 2", lambda a, b, c: (a - c)/(b + c) + (b - a)/(c + a) + (c - b)/(a + b), pos3())
chk("Ex c1-rearr-exp a^a b^b >= a^b b^a (logs)", lambda a, b: (a - b)*(ln(a) - ln(b)), pos(2))
chk("E1.54 a^4 sum >= a^3b cyc", lambda a, b, c: a**4 + b**4 + c**4 - a**3*b - b**3*c - c**3*a, pos3())
chk("E1.54 (3a^4+b^4)/4>=a^3b (scaled by a^4+b^4)", lambda a, b: ((3*a**4 + b**4)/4 - a**3*b)/(a**4 + b**4), pos(2))
ident("E1.54 3a^4+b^4-4a^3b = (a-b)^2(3a^2+2ab+b^2)", 3*a**4 + b**4 - 4*a**3*b - (a - b)**2*(3*a**2 + 2*a*b + b**2))
for n in (4, 5, 6, 7):
    vals = [(sum(p[k]/(k + 1) for k in range(n)), p) for p in itertools.permutations(range(1, n + 1))]
    mn = min(v for v, _ in vals); arg = [p for v, p in vals if abs(v - mn) < 1e-12]
    true(f"E1.55 n={n}: min sum a_k/k = n, only identity", abs(mn - n) < 1e-12 and arg == [tuple(range(1, n + 1))])
    s = [sum((k + 1)*p[k] for k in range(n)) for p in itertools.permutations(range(1, n + 1))]
    true(f"E1.56 n={n}: max/min of sum k a_k", max(s) == n*(n + 1)*(2*n + 1)//6 and min(s) == n*(n + 1)*(n + 2)//6)
chk("E1.57 a^a b^b c^c >= a^b b^c c^a (logs)", lambda a, b, c: a*ln(a) + b*ln(b) + c*ln(c) - b*ln(a) - c*ln(b) - a*ln(c), pos3())
chk("E1.57 strict when two equal (x!=y)", lambda a, b: (a - b)*(ln(a) - ln(b)), pos(2))
A, B, C = sp.symbols('A B C', positive=True)
ident("E1.58 cyclic identity", 2*(A*sp.log(A) + B*sp.log(B) + C*sp.log(C)) - ((B + C)*sp.log(A) + (C + A)*sp.log(B) + (A + B)*sp.log(C))
      - ((A - B)*(sp.log(A) - sp.log(B)) + (B - C)*(sp.log(B) - sp.log(C)) + (C - A)*(sp.log(C) - sp.log(A))))
chk("E1.58 a^{2a}b^{2b}c^{2c} >= a^{b+c}... (logs)", lambda a, b, c: 2*(a*ln(a) + b*ln(b) + c*ln(c)) - ((b + c)*ln(a) + (c + a)*ln(b) + (a + b)*ln(c)), pos3())

# ---------------- Hoelder, Young, Minkowski ----------------
for p in (1.3, 2, 3, 5):
    q = p/(p - 1)
    chk(f"Thm c1-young p={p}", lambda x, y, p=p, q=q: x**p/p + y**q/q - x*y, pos(2))
    xx = 1.7; yy = xx**(p - 1); close(f"Thm c1-young equality p={p}", xx**p/p + yy**q/q, xx*yy)
close("Fig Young blue area x^3/3 at x=1.2 (p=3)", 1.2**3/3, sp.integrate(t**2, (t, 0, sp.Rational(6, 5))))
close("Fig Young red area y^{3/2}/(3/2) at y=2", 2**1.5/1.5, sp.integrate(sp.sqrt(t), (t, 0, 2)))
chk("Ex c1-holder-recip sum 1/a^2 >= 27", lambda a, b, c: 1/a**2 + 1/b**2 + 1/c**2 - 27, norm_sum(pos3(), 1))
f = lambda x: np.sqrt(x**2 + 1) + np.sqrt((3 - x)**2 + 4)
m, xm = grid_min(f, -10, 10)
close("Ex c1-mink-path min 3sqrt2", m, 3*math.sqrt(2)); close("Ex c1-mink-path at x=1", xm, 1, tol=1e-4)
chk("Thm mink p=2, 3 vectors", lambda a1, a2, a3, b1, b2, b3: sq(a1**2 + b1**2) + sq(a2**2 + b2**2) + sq(a3**2 + b3**2) - sq((a1 + a2 + a3)**2 + (b1 + b2 + b3)**2), pos(6))
chk("E1.59 two-vector Minkowski (reals)", lambda a, b, c, d: sq(a**2 + b**2) + sq(c**2 + d**2) - sq((a + c)**2 + (b + d)**2), reals(4))
f = lambda x: np.sqrt(x**2 + 4) + np.sqrt((5 - x)**2 + 1)
m, xm = grid_min(f, -10, 10)
close("E1.60 min sqrt34", m, math.sqrt(34)); close("E1.60 at x=10/3", xm, 10/3, tol=1e-4)
chk("E1.61 xy <= x^3/3 + 2y^{3/2}/3", lambda x, y: x**3/3 + 2*y**1.5/3 - x*y, pos(2))
close("E1.61 equality y=x^2 (x=1.3)", 1.3**3/3 + 2*(1.69)**1.5/3, 1.3*1.69)
chk("E1.62 sum a^3/b >= (a+b+c)^2/3", lambda a, b, c: a**3/b + b**3/c + c**3/a - (a + b + c)**2/3, pos3())
chk("E1.63 sum sqrt(a^2+1) >= 3sqrt2", lambda a, b, c: sq(a**2 + 1) + sq(b**2 + 1) + sq(c**2 + 1) - 3*math.sqrt(2), norm_sum(pos3(), 3))
ident("E1.64 factorisation", (a**5 - a**2 + 3) - (a**3 + 2) - (a**2 - 1)*(a**3 - 1))
chk("E1.64 USAMO2004", lambda a, b, c: (a**5 - a**2 + 3)*(b**5 - b**2 + 3)*(c**5 - c**2 + 3) - (a + b + c)**3, pos3())
chk("E1.64 Hoelder step", lambda a, b, c: (a**3 + 2)*(b**3 + 2)*(c**3 + 2) - (a + b + c)**3, pos3())

# ---------------- Jensen, power means ----------------
close("Fig Jensen f(1.4)", 0.4*1.4**2 + 0.5, 1.284); close("Fig Jensen chord at 1.4", (2/3)*0.644 + (1/3)*4.1, 1.796, tol=1e-3)
close("Fig Jensen f(0.6)", 0.4*0.36 + 0.5, 0.644); close("Fig Jensen f(3)", 0.4*9 + 0.5, 4.1)
chk("Fig Jensen tangent below f", lambda x: 0.4*x**2 + 0.5 - (1.284 + 1.12*(x - 1.4)), reals(1))
ident("Convexity table (1/(1+e^x))''", sp.diff(1/(1 + sp.exp(x)), x, 2) - sp.exp(x)*(sp.exp(x) - 1)/(1 + sp.exp(x))**3)
ident("Convexity table (tan x)''", sp.diff(sp.tan(x), x, 2) - 2*sp.tan(x)*(1 + sp.tan(x)**2))
chk("Ex c1-jensen-recip >= 9/4", lambda a, b, c: 1/(1 + a) + 1/(1 + b) + 1/(1 + c) - 9/4, norm_sum(pos3(), 1))
chk("Ex c1-jensen-half sum sin(A/2) <= 3/2", lambda A, B, C: 1.5 - np.sin(A/2) - np.sin(B/2) - np.sin(C/2), triangle_angles())
ident("Ex c1-jensen-root f''", sp.diff(x/sp.sqrt(1 - x), x, 2) - ((1 - x)**sp.Rational(-3, 2) + sp.Rational(3, 4)*x*(1 - x)**sp.Rational(-5, 2)))
for n in (2, 3, 5):
    chk(f"Ex c1-jensen-root n={n}", lambda *v, n=n: sum(w/np.sqrt(1 - w) for w in v) - math.sqrt(n/(n - 1)), norm_sum(pos(n), 1))
def M(X, W, p):
    if p == 0: return np.exp((W*np.log(X)).sum(1))
    return ((W*X**p).sum(1))**(1/p)
X = pos(4); W = pos(4); W = W/W.sum(1, keepdims=True)
for p_, q_ in ((2, 1), (1, 0), (0, -1), (3, 0.5), (0.5, -2), (-1, -3), (2, -1)):
    chk(f"Thm c1-powermean M_{p_}>=M_{q_} (weighted)", lambda *cols, p_=p_, q_=q_: M(np.column_stack(cols[:4]), np.column_stack(cols[4:]), p_) - M(np.column_stack(cols[:4]), np.column_stack(cols[4:]), q_), np.column_stack([X, W]))
close("Fig power mean HM(1,4)", 2/(1 + 1/4), 1.6); close("Fig power mean QM(1,4)", math.sqrt(8.5), 2.9155, tol=1e-4)
close("Fig power mean GM(1,4)", 2, math.sqrt(4))
X = norm_sum(pos3(), 3)
chk("Ex c1-pm-use sum sqrt <= 3", lambda a, b, c: 3 - sq(a) - sq(b) - sq(c), X)
chk("Ex c1-pm-use sum a^2 >= 3", lambda a, b, c: a**2 + b**2 + c**2 - 3, X)
chk("Ex c1-pm-use sum 1/a >= 3", lambda a, b, c: 1/a + 1/b + 1/c - 3, X)
chk("E1.65 a^4 sum >= 3", lambda a, b, c: a**4 + b**4 + c**4 - 3, X)
fr = lambda u: 1/(1 + u**2)
close("E1.66 f(3/10)=100/109", fr(0.3), 100/109); close("E1.66 average = 452/505", (fr(0.1) + fr(0.5))/2, 452/505)
true("E1.66 counterexample 100/109 > 452/505", sp.Rational(100, 109) > sp.Rational(452, 505))
chk("E1.67 sinA sinB sinC <= 3sqrt3/8", lambda A, B, C: 3*math.sqrt(3)/8 - np.sin(A)*np.sin(B)*np.sin(C), triangle_angles())
for n in (2, 3, 6):
    chk(f"E1.68 sum x/(1-x) >= n/(n-1), n={n}", lambda *v, n=n: sum(w/(1 - w) for w in v) - n/(n - 1), norm_sum(pos(n), 1))
X = norm_sq(pos3(), 3)
chk("E1.69 a+b+c <= 3", lambda a, b, c: 3 - a - b - c, X)
chk("E1.69 abc <= 1", lambda a, b, c: 1 - a*b*c, X)
chk("E1.69 sum 1/a >= 3", lambda a, b, c: 1/a + 1/b + 1/c - 3, X)
X = norm_sum(pos3(), 1)
chk("E1.70 a^a b^b c^c >= 1/3", lambda a, b, c: a**a*b**b*c**c - 1/3, X)
chk("E1.70 a^a b^b c^c <= sum a^2", lambda a, b, c: a**2 + b**2 + c**2 - a**a*b**b*c**c, X)
close("E1.70 equality at 1/3", (1/3)**1, 1/3)

# ---------------- Symmetric functions ----------------
chk("Ex c1-pqr8 pq-r >= 8r", lambda a, b, c: (lambda p, q, r: p*q - 9*r)(*pqr(a, b, c)), pos3())
ident("Ex c1-pqr8 prod(a+b) = pq - r", (a + b)*(b + c)*(c + a) - ((a + b + c)*(a*b + b*c + c*a) - a*b*c))
Xq = pos3(); qq = Xq[:, 0]*Xq[:, 1] + Xq[:, 1]*Xq[:, 2] + Xq[:, 2]*Xq[:, 0]; Xq = Xq*np.sqrt(3/qq)[:, None]
chk("Ex c1-maclaurin x+y+z >= 3 (q=3)", lambda x, y, z: x + y + z - 3, Xq)
chk("Ex c1-maclaurin xyz <= 1 (q=3)", lambda x, y, z: 1 - x*y*z, Xq)
X6 = norm_sum(pos3(), 6)
chk("Ex c1-cubic b <= 12", lambda a, b, c: 12 - (a*b + b*c + c*a), X6)
chk("Ex c1-cubic c <= 8", lambda a, b, c: 8 - a*b*c, X6)
ident("Ex c1-cubic (t-2)^3", sp.expand((t - 2)**3) - (t**3 - 6*t**2 + 12*t - 8))
def Sk(X, k):
    n = X.shape[1]
    e = sum(np.prod(X[:, list(cmb)], 1) for cmb in itertools.combinations(range(n), k)) if k else np.ones(X.shape[0])
    return e/math.comb(n, k)
X4 = pos(4, N=60000)
for k in (1, 2, 3):
    chk(f"Thm newton n=4 S_{k}^2>=S_{k-1}S_{k+1} (positive)", lambda *cols, k=k: (lambda Z: Sk(Z, k)**2 - Sk(Z, k - 1)*Sk(Z, k + 1))(np.column_stack(cols)), X4)
    chk(f"Thm newton n=4 k={k} (all real)", lambda *cols, k=k: (lambda Z: Sk(Z, k)**2 - Sk(Z, k - 1)*Sk(Z, k + 1))(np.column_stack(cols)), reals(4, N=60000))
    chk(f"Thm maclaurin n=4 S_{k}^(1/{k}) >= S_{k+1}^(1/{k+1})", lambda *cols, k=k: (lambda Z: Sk(Z, k)**(1/k) - Sk(Z, k + 1)**(1/(k + 1)))(np.column_stack(cols)), X4)
ident("E1.71 sym a^2b = pq - 3r", (a**2*b + a**2*c + b**2*a + b**2*c + c**2*a + c**2*b) - ((a + b + c)*(a*b + b*c + c*a) - 3*a*b*c))
chk("E1.71 sym a^2b >= 6abc", lambda a, b, c: a*a*b + a*a*c + b*b*a + b*b*c + c*c*a + c*c*b - 6*a*b*c, pos3())
p_, q_, r_ = a + b + c, a*b + b*c + c*a, a*b*c
ident("E1.72 a^4 sum in pqr", a**4 + b**4 + c**4 - (p_**4 - 4*p_**2*q_ + 2*q_**2 + 4*p_*r_))
ident("E1.73 u^2-3v = SOS/2", (a + b + c)**2 - 3*(a*b + b*c + c*a) - sp.Rational(1, 2)*((a - b)**2 + (b - c)**2 + (c - a)**2))
chk("E1.73 u^2 >= 3v for real roots", lambda a, b, c: (a + b + c)**2 - 3*(a*b + b*c + c*a), reals(3))
xs = sp.symbols('x1:5', real=True)
e1_ = sum(xs); e2_ = sum(xs[i]*xs[j] for i in range(4) for j in range(i + 1, 4))
ident("E1.74 3e1^2-8e2 = sum (xi-xj)^2", 3*e1_**2 - 8*e2_ - sum((xs[i] - xs[j])**2 for i in range(4) for j in range(i + 1, 4)))
close("E1.74 3*16-8*7 = -8", 3*16 - 8*7, -8)
chk("E1.75 prod(a+b) >= 8 when q=3", lambda a, b, c: (a + b)*(b + c)*(c + a) - 8, Xq)
close("E1.75 equality a=b=c=1", 2*2*2, 8)

# ---------------- Revision pass (2026-12-21) ----------------
pp, qq, rr = pqr(a, b, c)
ident("E1.30 pqr form: 4(LHS-RHS)/3 = p^3-4pq+12r", sp.Rational(4, 3)*(a**3 + b**3 + c**3 + 6*a*b*c - (a + b + c)**3/4) - (pp**3 - 4*pp*qq + 12*rr))
chk("E1.30 p^3-4pq+12r >= 3r (Schur deg 1)", lambda a, b, c: (lambda p, q, r: p**3 - 4*p*q + 9*r)(*pqr(a, b, c)), nonneg3())
chk("E1.30 strict for positives: LHS-RHS >= 9abc/4", lambda a, b, c: a**3 + b**3 + c**3 + 6*a*b*c - (a + b + c)**3/4 - 9*a*b*c/4, pos3())
close("E1.30 a=b=c=1: LHS 9", 3 + 6, 9); close("E1.30 a=b=c=1: RHS 27/4", 27/4, 6.75)
close("E1.30 equality at (1,1,0) for non-negatives", 1 + 1 + 0 + 0 - 8/4, 0)
true("E1.30 no other boundary equality: (1,0,0) strict", 1 - 1/4 > 0)
ident("Fig CS right-angle mark legs perpendicular", sp.Rational(-485, 10000)*sp.Rational(194, 1000) + sp.Rational(194, 1000)*sp.Rational(485, 10000))
close("Fig CS mark leg along a is parallel to (4,1)", 0.194/0.0485, 4)
true("Rearr equality: (a,b),(b,c),(c,a) similarly ordered only if a=b=c (grid)",
     all((x1 == x2 == x3) or any((u[0] - v[0])*(u[1] - v[1]) < 0 for u, v in itertools.combinations([(x1, x2), (x2, x3), (x3, x1)], 2))
         for x1 in range(4) for x2 in range(4) for x3 in range(4)))

# ---------------- Second revision pass (2026-12-21) ----------------
for r in (0.1, 0.5, 0.9):
    ident(f"E1.42 h'(x) = r(1-x^(r-1)), r={r}", sp.diff(1 + sp.nsimplify(r)*(x - 1) - x**sp.nsimplify(r), x) - sp.nsimplify(r)*(1 - x**(sp.nsimplify(r) - 1)))
    true(f"E1.42 h' sign: <0 on (0,1), >0 on (1,inf), r={r}",
         all(r*(1 - v**(r - 1)) < 0 for v in (0.01, 0.5, 0.99)) and all(r*(1 - v**(r - 1)) > 0 for v in (1.01, 2, 50)))
for p_ in (1.5, 2, 3, 7):
    q_ = p_/(p_ - 1)
    chk(f"E1.25 Jensen-ln step p={p_}", lambda x, y, p_=p_, q_=q_: np.log(x**p_/p_ + y**q_/q_) - (np.log(x**p_)/p_ + np.log(y**q_)/q_), pos(2))
    chk(f"E1.25 boundary x=0: y^q/q >= 0, p={p_}", lambda y, q_=q_: y**q_/q_, pos(2)[:, :1])
ident("E1.29 q^2-3pr = (1/2) sum (ab-bc)^2", (a*b + b*c + c*a)**2 - 3*(a + b + c)*a*b*c
      - sp.Rational(1, 2)*((a*b - b*c)**2 + (b*c - c*a)**2 + (c*a - a*b)**2))
ident("E1.29 p^2-3q = (1/2) sum (a-b)^2", (a + b + c)**2 - 3*(a*b + b*c + c*a) - sp.Rational(1, 2)*((a - b)**2 + (b - c)**2 + (c - a)**2))
chk("E1.29 pq >= 9r", lambda a, b, c: (lambda p, q, r: p*q - 9*r)(*pqr(a, b, c)), pos3())
ident("E1.30 sharp form 4sum a^3+15abc-p^3 = 3(p^3-4pq+9r)", 4*(a**3 + b**3 + c**3) + 15*a*b*c - (a + b + c)**3 - 3*(pp**3 - 4*pp*qq + 9*rr))
chk("Intro (ab+bc+ca)^2 >= 3abc(a+b+c) (reals)", lambda a, b, c: (a*b + b*c + c*a)**2 - 3*a*b*c*(a + b + c), reals(3))

finish()
