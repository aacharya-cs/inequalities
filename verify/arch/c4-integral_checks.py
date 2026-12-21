import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section "Functional and integral inequalities" (c4-integral).
# Integral inequalities are checked on random families of functions (polynomials, exponential sums, monotone and convex
# families) with scipy quadrature, including near-extremal perturbations; the extremal values are checked with close().
from scipy.integrate import quad
import warnings; warnings.filterwarnings("ignore")
from math import pi, e as E, log, sqrt, exp

x, t, a, b, nn = sp.symbols('x t a b n', positive=True)
Q = lambda f, lo=0, hi=1: quad(f, lo, hi, limit=200)[0]
K = 300   # functions per family

def rpoly(deg=None, scale=1.0):
    d = int(rng.integers(1, 7)) if deg is None else deg
    return np.polynomial.Polynomial(rng.normal(0, scale, d + 1))
def worst(vals): return min(vals)
def fam_check(name, gap, gen, k=K):
    """gap(f) must be >= 0 for every generated f; records the minimum relative gap."""
    v = [gap(gen()) for _ in range(k)]
    true(name, worst(v) >= -1e-9, f"min gap {worst(v):.3e}")

# ---- T1 (testbed) int f^2/(1+x) >= (2/3)(int f)^2 ----
def g1():
    if rng.random() < 0.3:   # near the extremal f = c(1+x)
        p = np.polynomial.Polynomial([1, 1]) + rpoly(3, 0.05); return p
    return rpoly()
fam_check("T1 int f^2/(1+x) >= (2/3)(int f)^2", lambda p: Q(lambda s: p(s)**2/(1+s)) - 2/3*Q(p)**2, g1)
close("T1 equality f=(2/3)(1+x)", Q(lambda s: (2/3*(1+s))**2/(1+s)), 2/3)
close("T1 int f = 1 for f=(2/3)(1+x)", Q(lambda s: 2/3*(1+s)), 1)

fam_check("T1 variation w=1/x: int f^2/x >= 2 (int f)^2", lambda p: Q(lambda s: (s*p(s))**2/s) - 2*Q(lambda s: s*p(s))**2, lambda: rpoly())
close("T1 variation equality f=2x", Q(lambda s: 4*s*s/s), 2)
# ---- T2 (int f sin)^2 <= (pi/2) int f^2 on [0,pi] ----
fam_check("T2 (int_0^pi f sin)^2 <= pi/2 int f^2", lambda p: pi/2*Q(lambda s: p(s)**2, 0, pi) - Q(lambda s: p(s)*np.sin(s), 0, pi)**2,
          lambda: rpoly(scale=0.5))
close("T2 int_0^pi sin^2 = pi/2", Q(lambda s: np.sin(s)**2, 0, pi), pi/2)

# ---- T3 f(0)=0 => int f'^2 >= 3 (int f)^2 ; equality f=2x-x^2 ----
def g3():
    c = rng.normal(0, 1, int(rng.integers(1, 7))); c = np.concatenate([[0], c])
    if rng.random() < 0.3: c = np.zeros(4); c[1], c[2] = 2, -1; c += np.concatenate([[0], rng.normal(0, .03, 3)])
    return np.polynomial.Polynomial(c)
fam_check("T3 int f'^2 >= 3(int f)^2 when f(0)=0", lambda p: Q(lambda s: p.deriv()(s)**2) - 3*Q(p)**2, g3)
ident("T3 int f = int (1-x) f' (parts), f = x^3", sp.integrate(x**3, (x, 0, 1)) - sp.integrate((1-x)*3*x**2, (x, 0, 1)))
close("T3 equality f=2x-x^2", Q(lambda s: (2-2*s)**2), 3*Q(lambda s: 2*s - s*s)**2)
close("T3 int (1-x)^2 = 1/3", Q(lambda s: (1-s)**2), 1/3)

# ---- T4 Carlson (int f)^4 <= pi^2 int f^2 int x^2 f^2 on [0,inf) ----
def g4():
    k = int(rng.integers(1, 4)); c = rng.uniform(0.1, 2, k); al = rng.uniform(0.2, 3, k)
    typ = rng.integers(0, 3)
    if typ == 0: return lambda s: np.sum(c * np.exp(-al * s))
    if typ == 1: return lambda s: np.sum(c / (1 + (al * s)**2))
    return lambda s: np.sum(c * s * np.exp(-al * s * s))
def carl(f):
    I = quad(f, 0, np.inf, limit=400)[0]; A = quad(lambda s: f(s)**2, 0, np.inf, limit=400)[0]
    B = quad(lambda s: s*s*f(s)**2, 0, np.inf, limit=400)[0]
    return (pi**2*A*B - I**4) / (pi**2*A*B)
fam_check("T4 Carlson inequality (relative gap)", carl, g4, k=200)
close("T4 Carlson equality f=1/(1+x^2)", carl(lambda s: 1/(1+s*s)), 0, tol=1e-7)
ident("T4 int_0^oo dx/(a+bx^2) = pi/(2 sqrt(ab))", sp.integrate(1/(a+b*x**2), (x, 0, sp.oo)) - sp.pi/(2*sp.sqrt(a*b)))
A_, B_ = sp.symbols('A B', positive=True)
ident("T4 choice a=B, b=A: (aA+bB) pi/(2sqrt(ab)) = pi sqrt(AB)", (B_*A_ + A_*B_)*sp.pi/(2*sp.sqrt(A_*B_)) - sp.pi*sp.sqrt(A_*B_))

# ---- T5 (testbed) int x^n e^x > (e-1)/(n+1); reversed for e^{-x} ----
true("T5 int x^n e^x > (e-1)/(n+1), n=1..25", all(Q(lambda s: s**k*np.exp(s)) > (E-1)/(k+1) for k in range(1, 26)))
true("T5 variation int x^n e^-x < (1-1/e)/(n+1)", all(Q(lambda s: s**k*np.exp(-s)) < (1-1/E)/(k+1) for k in range(1, 26)))
close("T5 n=1 exact value 1", Q(lambda s: s*np.exp(s)), 1)

# ---- T6 int sqrt(x)/(1+x) = 2 - pi/2 < (2/3) ln 2 ----
close("T6 exact value 2-pi/2", Q(lambda s: np.sqrt(s)/(1+s)), 2 - pi/2)
true("T6 2-pi/2 < (2/3)ln2", 2 - pi/2 < 2/3*log(2), f"{2-pi/2:.5f} < {2/3*log(2):.5f}")

# ---- T7 f decreasing positive => int x f^2 int f <= int f^2 int x f ----
def g7():
    c = rng.exponential(1, int(rng.integers(1, 6))); c0 = rng.uniform(0.01, 1)
    if rng.random() < 0.5: return lambda s: c0 + np.sum(c * (1 - s)**np.arange(1, len(c)+1))
    lam = rng.uniform(0, 8); return lambda s: c0 + np.exp(-lam*s)
fam_check("T7 weighted Chebyshev for decreasing f", lambda f: Q(lambda s: f(s)**2)*Q(lambda s: s*f(s)) - Q(lambda s: s*f(s)**2)*Q(f), g7)
true("T7 fails for an increasing f (sign check)", Q(lambda s: (1+s)**2)*Q(lambda s: s*(1+s)) - Q(lambda s: s*(1+s)**2)*Q(lambda s: 1+s) < 0)

# ---- T8 (testbed) 1/(x+1/2) < ln(1+1/x) < (1/x+1/(x+1))/2 ----
X = np.exp(rng.uniform(-8, 8, 200000)).reshape(-1, 1)
chk("T8 left 1/(x+1/2) < ln(1+1/x)", lambda s: np.log1p(1/s) - 1/(s+0.5), X)
chk("T8 right ln(1+1/x) < (1/x+1/(x+1))/2", lambda s: (1/s + 1/(s+1))/2 - np.log1p(1/s), X)

true("T8 variation ln n < H_n - 1/2 - 1/(2n), n=2..3000", all(log(k) < sum(1/j for j in range(1, k+1)) - 0.5 - 1/(2*k) for k in range(2, 3000)))
true("T8 variation 1/k < ln((2k+1)/(2k-1))", all(1/k < log((2*k+1)/(2*k-1)) for k in range(1, 5000)))
# ---- T9 ln2 - 1/(4n) < S_n < ln((4n+1)/(2n+1)) < ln 2 ----
ok = True
for k in range(1, 3000):
    S = sum(1/j for j in range(k+1, 2*k+1))
    if not (log(2) - 1/(4*k) < S < log((4*k+1)/(2*k+1)) < log(2)): ok = False
true("T9 harmonic sandwich n=1..2999", ok)
ident("T9 telescoping: sum_{k=n}^{2n-1}(1/k+1/(k+1))/2 = S_n + 1/(4n) at n=5",
      sum(sp.Rational(1, 2)*(sp.Rational(1, j)+sp.Rational(1, j+1)) for j in range(5, 10)) - (sum(sp.Rational(1, j) for j in range(6, 11)) + sp.Rational(1, 20)))

# ---- T10 identric mean ----
P = pos(2); lo_, hi_ = P.min(1), P.max(1); m = hi_/lo_ > 1 + 1e-6; lo_, hi_ = lo_[m], hi_[m]
lnI = (hi_*np.log(hi_) - lo_*np.log(lo_))/(hi_ - lo_) - 1
chk("T10 identric > geometric", lambda u, v: lnI - 0.5*(np.log(u)+np.log(v)), np.column_stack([lo_, hi_]))
chk("T10 identric < arithmetic", lambda u, v: np.log((u+v)/2) - lnI, np.column_stack([lo_, hi_]))
ident("T10 ln I = average of ln t on [a,b]", sp.simplify(sp.integrate(sp.log(t), (t, a, a+b))/b - (((a+b)*sp.log(a+b) - a*sp.log(a))/b - 1)))

# ---- T11 refined Hermite--Hadamard; 24/35 < ln 2 < 17/24 ----
def g11():
    typ = rng.integers(0, 3)
    if typ == 0:
        c = np.abs(rng.normal(0, 1, int(rng.integers(3, 7)))); c[0:2] = rng.normal(0, 3, 2)
        c[3::2] = 0   # even powers only above degree 1, so convex on the whole line
        return np.polynomial.Polynomial(c), -2.0
    if typ == 1:
        k = rng.uniform(-4, 4); return (lambda s: np.exp(k*s)), -2.0
    c0 = rng.uniform(0.05, 2); return (lambda s: 1/(s + c0)), 0.0
ok = True
for _ in range(K):
    f, left = g11(); aa = rng.uniform(left, 1); bb = aa + rng.uniform(0.1, 3)
    mm_ = (aa+bb)/2; q1, q3 = (3*aa+bb)/4, (aa+3*bb)/4
    avg = Q(f, aa, bb)/(bb-aa); tol = 1e-10*max(1, abs(avg))
    chain = [f(mm_), (f(q1)+f(q3))/2, avg, (f(aa)+2*f(mm_)+f(bb))/4, (f(aa)+f(bb))/2]
    if any(chain[i] > chain[i+1] + tol for i in range(4)): ok = False
true("T11 chain f(m) <= (f(q1)+f(q3))/2 <= avg <= (f(a)+2f(m)+f(b))/4 <= (f(a)+f(b))/2", ok)
true("T11 24/35 < ln 2 < 17/24", 24/35 < log(2) < 17/24, f"{24/35:.5f} < {log(2):.5f} < {17/24:.5f}")
close("T11 left value for 1/x on [1,2]", (1/1.25 + 1/1.75)/2, 24/35)
close("T11 right value for 1/x on [1,2]", (1 + 2/1.5 + 1/2)/4, 17/24)

# ---- T12 (testbed) subadditive and f(x) <= x on R forces f(x)=x; on (0,inf) f=x/2 escapes ----
Y = rng.uniform(0, 50, (100000, 2))
chk("T12 variation: f=x/2 subadditive on (0,inf)", lambda u, v: (u/2 + v/2) - (u+v)/2, Y)
chk("T12 variation: f=x/2 <= x on (0,inf)", lambda u, v: u - u/2, Y)

# ---- T13 |f(x)-f(y)| <= (x-y)^2 forces constant: telescoping bound n((y-x)/n)^2 -> 0 ----
true("T13 n*((y-x)/n)^2 = (y-x)^2/n decreases to 0", all(abs(k*((7.0)/k)**2 - 49/k) < 1e-9 for k in range(1, 1000)) and 49/10**6 < 1e-4)
true("T13 a non-constant linear f violates it near the diagonal", abs(0.3*0.01) > 0.01**2)

# ---- T14 f(x+y) >= f(x)f(y), f(x) >= 1+x  =>  f = e^x ----
Z = rng.uniform(-5, 5, (100000, 2))
chk("T14 e^x satisfies f(x+y) >= f(x)f(y) (equality)", lambda u, v: np.exp(u+v) - np.exp(u)*np.exp(v), Z)
chk("T14 e^x >= 1+x", lambda u, v: np.exp(u) - 1 - u, Z)
true("T14 (1+x/n)^n increases to e^x (x=2.5, n>|x|)", all((1+2.5/k)**k < (1+2.5/(k+1))**(k+1) < exp(2.5) for k in range(3, 2000)))
true("T14 (1+x/n)^n increases to e^x (x=-2.5, n>|x|)", all((1-2.5/k)**k < (1-2.5/(k+1))**(k+1) < exp(-2.5) for k in range(3, 2000)))
true("T14 f=2e^x fails f(0)>=f(0)^2", not (2 >= 4))

# ---- T15 int f >= 1/3 + int f(x^2)^2 forces f = sqrt x ----
close("T15 sqrt x attains equality", Q(np.sqrt) - 1/3 - Q(lambda s: s*s), 0, tol=1e-9)
def g15():
    p = rpoly(scale=0.3); return lambda s: np.sqrt(s) + p(s)
ok = True
for _ in range(K):
    f = g15()
    lhs = Q(f) - 1/3 - Q(lambda s: f(s*s)**2); rhs = -Q(lambda s: (f(s*s) - s)**2)
    if abs(lhs - rhs) > 1e-7 or lhs > 1e-9: ok = False
true("T15 identity int f - 1/3 - int f(x^2)^2 = -int (f(t^2)-t)^2", ok)

# ---- T16 drill: f(0)=0, f(1)=1 => int (1+x) f'^2 >= 1/ln 2 ----
def g16():
    c = rng.normal(0, 1, int(rng.integers(1, 6))); p = np.polynomial.Polynomial(np.concatenate([[0], c]))
    return lambda s: p(s)/p(1.0), lambda s: p.deriv()(s)/p(1.0)
ok = True; mn = 1e9
for _ in range(K):
    f, fd = g16()
    if not np.isfinite(fd(0.5)): continue
    mn = min(mn, Q(lambda s: (1+s)*fd(s)**2) - 1/log(2))
true("T16 int (1+x)f'^2 >= 1/ln2", mn >= -1e-9, f"min gap {mn:.3e}")
close("T16 equality f = ln(1+x)/ln2", Q(lambda s: (1+s)*(1/((1+s)*log(2)))**2), 1/log(2))

# ---- T17 drill decoy: inf of int x f^2 with int f = 1 is 0 ----
vals = []
for dl in [1e-2, 1e-4, 1e-8, 1e-16, 1e-30]:
    L = log((1+dl)/dl)
    v = quad(lambda s: s/(L*(s+dl))**2, 0, 1, points=[dl], limit=500)[0]; vals.append(v)
    close(f"T17 family delta={dl:g}: int f = 1", quad(lambda s: 1/(L*(s+dl)), 0, 1, points=[dl], limit=500)[0], 1, tol=1e-6)
    true(f"T17 family delta={dl:g}: int x f^2 <= 1/L", v <= 1/L + 1e-9, f"{v:.4e} <= {1/L:.4e}")
true("T17 values decrease towards 0", all(vals[i] > vals[i+1] for i in range(len(vals)-1)) and vals[-1] < 0.015)
true("T17 the tempting partner 1/x is not integrable (int_eps^1 1/x = ln(1/eps) unbounded)", log(1e30) > 69)

for eps in (0.5, 0.1, 0.01):
    cst = 1/log(1/eps)
    close(f"T17 on [eps,1] f=c/x: int f=1 (eps={eps})", quad(lambda s: cst/s, eps, 1)[0], 1)
    close(f"T17 on [eps,1] min = 1/ln(1/eps) (eps={eps})", quad(lambda s: s*(cst/s)**2, eps, 1)[0], 1/log(1/eps))
# ---- T18 drill: Opial int_0^a |f f'| <= (a/2) int f'^2, f(0)=0 ----
ok = True; mn = 1e9
for _ in range(K):
    c = rng.normal(0, 1, int(rng.integers(1, 7))); p = np.polynomial.Polynomial(np.concatenate([[0], c])); dp = p.deriv()
    A = rng.uniform(0.1, 3)
    if rng.random() < 0.3: p = np.polynomial.Polynomial([0, 1]) + np.polynomial.Polynomial(np.concatenate([[0, 0], rng.normal(0, .02, 3)])); dp = p.deriv()
    g = A/2*Q(lambda s: dp(s)**2, 0, A) - quad(lambda s: abs(p(s)*dp(s)), 0, A, limit=400)[0]
    mn = min(mn, g)
true("T18 Opial inequality", mn >= -1e-9, f"min gap {mn:.3e}")
close("T18 equality f = cx (c=1.7, a=2)", quad(lambda s: 1.7*s*1.7, 0, 2)[0], 2/2*quad(lambda s: 1.7**2, 0, 2)[0])

# ---- T19 drill: f decreasing => int_0^a f >= a int_0^1 f ----
ok = True
for _ in range(K):
    f = g7(); A = rng.uniform(0.001, 0.999)
    if Q(f, 0, A) < A*Q(f) - 1e-12: ok = False
true("T19 int_0^a f >= a int_0^1 f for decreasing f", ok)
true("T19 fails for increasing f=x (a=1/2)", Q(lambda s: s, 0, .5) < .5*Q(lambda s: s))

# ---- T20 drill: (int f)(int x^2 f) >= (int x f)^2 for f >= 0 ----
def g20():
    p = rpoly(); return lambda s: p(s)**2 + (0 if rng.random() < .5 else 1e-3)
fam_check("T20 (int f)(int x^2 f) >= (int x f)^2", lambda f: Q(f)*Q(lambda s: s*s*f(s)) - Q(lambda s: s*f(s))**2, g20)
ident("T20 gap = (1/2) iint f(x)f(y)(x-y)^2 (f=1+t)", sp.integrate(1+t, (t, 0, 1))*sp.integrate(t**2*(1+t), (t, 0, 1)) - sp.integrate(t*(1+t), (t, 0, 1))**2
      - sp.Rational(1, 2)*sp.integrate(sp.integrate((1+x)*(1+t)*(x-t)**2, (x, 0, 1)), (t, 0, 1)))

finish()
