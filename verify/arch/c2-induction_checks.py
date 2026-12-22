"""Checks for chapters/arch/c2-induction.tex and c2-induction-sol.tex."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
from fractions import Fraction as Fr

n, u, v, x, y, s, p, t = sp.symbols('n u v x y s p t', positive=True)

# T01: sum 1/k^3 <= 5/4 - 1/(2n^2) for n>=2, step identity, constants
ident("T01 step drop", sp.Rational(1, 2)/n**2 - sp.Rational(1, 2)/(n+1)**2 - (2*n+1)/(2*n**2*(n+1)**2))
ident("T01 step reduces", (2*n+1)*(n+1) - 2*n**2 - (3*n+1))
S = Fr(0)
for k in range(1, 3001):
    S += Fr(1, k**3)
    if k >= 2: true(f"T01 strengthened n={k}", S <= Fr(5, 4) - Fr(1, 2*k*k)) if k in (2, 3, 4, 10, 100, 3000) else None
    true(f"T01 < 5/4 n={k}", S < Fr(5, 4)) if k in (1, 2, 50, 3000) else None
true("T01 equality at n=2", Fr(9, 8) == Fr(5, 4) - Fr(1, 8))
close("T01 constant m=3", 1 + Fr(1, 8) + Fr(1, 27) + Fr(1, 18), 263/216)
true("T01 263/216<1.218", Fr(263, 216) < Fr(1218, 1000))

# T02: prod (1+2^-k) <= 3(1-2^-n)
P = Fr(1)
for k in range(1, 60):
    P *= 1 + Fr(1, 2**k)
    true(f"T02 n={k}", P <= 3*(1 - Fr(1, 2**k))) if k in (1, 2, 3, 10, 59) else None
ident("T02 step", (1-2*u)*(1+u) - (1 - u - 2*u**2))
close("T02 limit", float(P), 2.384231029)

# T03: nested radical
for N_ in [2, 3, 5, 10, 40, 200]:
    R = math.sqrt(N_)
    ok = R < N_ + 1
    for m in range(N_-1, 1, -1):
        R = math.sqrt(m*R); ok = ok and R < m + 1
    true(f"T03 n={N_} R_m<m+1 and R_2<3", ok and R < 3, f"R2={R:.6f}")
close("T03 limit about 2.761", round(R, 3), 2.761)
ident("T03 (m+1)^2-m(m+2)=1", (n+1)**2 - n*(n+2) - 1)

# T04: x_{n+1}=x/(1+x^2), 1/sqrt(3n-2) <= x_n <= 1/sqrt(n)
xs = 1.0; ok = True
for k in range(1, 200001):
    ok = ok and (1/math.sqrt(3*k-2) - 1e-15 <= xs <= 1/math.sqrt(k) + 1e-15) and xs <= 1/math.sqrt(2*k-1) + 1e-15
    xs = xs/(1+xs*xs)
true("T04 bounds n<=2e5 (and sharper 1/sqrt(2n-1))", ok)
ident("T04 upper step", (n+1)**2 - n*(n+1) - (n+1))
ident("T04 lower step", (3*n-2)*(3*n+1) - (3*n-1)**2 - (3*n-3))
ident("T04 model fails by 1", (2*n+1)**2 - 2*n*(2*n+2) - 1)
X_ = sp.symbols('X', positive=True)
ident("T04 squared recursion", ((1+X_**2)/X_)**2 - (1/X_**2 + 2 + X_**2))
ident("T04 f'", sp.diff(X_/(1+X_**2), X_) - (1-X_**2)/(1+X_**2)**2)

# T05: Newton for sqrt2
a_ = Fr(1); r2 = sp.sqrt(2)
for k in range(2, 8):
    a_ = (a_ + 2/a_)/2
    e = sp.Rational(a_.numerator, a_.denominator) - r2
    true(f"T05 n={k} 0<e<=10^-2^(n-2)", (e > 0) and (e <= sp.Rational(1, 10**(2**(k-2)))), f"e={float(e):.3e}")
A_ = sp.symbols('A', positive=True)
ident("T05 error recursion", (A_ + 2/A_)/2 - r2 - (A_ - r2)**2/(2*A_))
true("T05 a4", Fr(577, 408) == (lambda q: (q+2/q)/2)((lambda q: (q+2/q)/2)(Fr(3, 2))))

# T06: 1/(1+x)
g = (math.sqrt(5)-1)/2; xs = 1.0; ok = True
for k in range(1, 60):
    ok = ok and 0.5 <= xs <= 1 and abs(xs-g) <= 0.5*(4/9)**(k-1) + 1e-15
    xs = 1/(1+xs)
true("T06 interval and contraction", ok)
close("T06 fixed point", g*g + g, 1)
true("T06 base", (3-math.sqrt(5))/2 < 0.5)

# T07: sum 1/(1+a_i) >= n/(1+G) for a_i>=1, lemma identity, counterexample
a, b = sp.symbols('a b', positive=True)
ident("T07 lemma identity", (1/(1+a**2) + 1/(1+b**2) - 2/(1+a*b)) - (a*b-1)*(a-b)**2/((1+a**2)*(1+b**2)*(1+a*b)))
for nn in [2, 3, 5, 8]:
    Z = np.exp(rng.uniform(0, 5, (N//4, nn))); Z[:N//20] = 1 + 1e-3*rng.random((N//20, nn))
    G = np.exp(np.log(Z).mean(1))
    chk(f"T07 n={nn}", lambda *c: (1/(1+np.column_stack(c))).sum(1) - nn/(1+np.exp(np.log(np.column_stack(c)).mean(1))), Z)
true("T07 mixed fails", 1/5 + 16/17 < 4/3)
T_ = sp.symbols('T', real=True)
ident("T07 phi''", sp.diff(1/(1+sp.exp(T_)), T_, 2) - sp.exp(T_)*(sp.exp(T_)-1)/(1+sp.exp(T_))**3)

# T08: midpoint Jensen backward mean
Xs = rng.uniform(-3, 3, (N//4, 5)); m = Xs[:, :4].mean(1)
true("T08 appended mean is a fixed point", np.allclose(np.column_stack([Xs[:, :4], m]).mean(1), m))
chk("T08 sample convex f=exp", lambda *c: np.exp(np.column_stack(c)).mean(1) - np.exp(np.column_stack(c).mean(1)), Xs)

# T09: Ky Fan
ident("T09 two-variable", (1-s+p)*s**2 - p*(2-s)**2 - (1-s)*(s**2-4*p))
ident("T09 s^2-4p", (x+y)**2 - 4*x*y - (x-y)**2)
for nn in [2, 3, 4, 7]:
    Z = rng.uniform(1e-6, 0.5, (N//4, nn)); Z[:N//20, :] = 0.5
    chk(f"T09 KyFan n={nn}", lambda *c: (lambda Z: np.exp(np.log(1-Z).mean(1))/(1-Z).mean(1) - np.exp(np.log(Z).mean(1))/Z.mean(1))(np.column_stack(c)), Z)
ident("T09 phi''", sp.diff(sp.log(x/(1-x)), x, 2) - (2*x-1)/(x**2*(1-x)**2))

# T10: prod(1-a) <= 1/(1+S); variation prod(1+a) <= 1/(1-S)
for nn in [1, 2, 4, 7]:
    U = rng.uniform(0, 1, (N//4, nn)); U[:N//20, 0] = 1.0
    chk(f"T10 n={nn}", lambda *c: (lambda U: 1/(1+U.sum(1)) - np.prod(1-U, 1))(np.column_stack(c)), U)
    W = rng.dirichlet(np.ones(nn+1), N//4)[:, :nn]
    chk(f"T10 variation n={nn}", lambda *c: (lambda U: 1/(1-U.sum(1)) - np.prod(1+U, 1))(np.column_stack(c)), W)
S_ = sp.symbols('S', nonnegative=True)
ident("T10 step", (1+S_) - (1-a)*(1+S_+a) - a*(S_+a))
ident("T10 variation step", (1-S_) - (1+a)*(1-S_-a) - a*(S_+a))

# T11: sum - prod <= n-1
for nn in [1, 2, 3, 6]:
    U = rng.uniform(0, 1, (N//4, nn)); U[:N//10, 1:] = 1.0
    chk(f"T11 n={nn}", lambda *c: (lambda U: nn-1 - U.sum(1) + np.prod(U, 1))(np.column_stack(c)), U)
true("T11 equality n-1 ones", abs(4 + 0.3 - 0.3 - 4) < 1e-12)

# T12: prod(1+a) >= 2^n/(n+1) (1+S), a_i>=1
F = (n+2)*u*v - 2*(n+1)*(u+v-1)
ident("T12 corner expansion", F - ((n+2)*(u-n-1)*(v-2) + 2*(u-n-1) + n*(n+1)*(v-2)))
for nn in [2, 3, 5]:
    Z = 1 + np.exp(rng.uniform(-8, 3, (N//4, nn))); Z[:N//20] = 1.0
    chk(f"T12 n={nn}", lambda *c: (lambda Z: np.prod(1+Z, 1) - 2**nn/(nn+1)*(1+Z.sum(1)))(np.column_stack(c)), Z)

# T13: Bonferroni
for nn in [2, 3, 4, 6]:
    U = rng.uniform(0, 1, (N//4, nn)); U[:N//20, 2:] = 0.0
    def bon(*c):
        U = np.column_stack(c); e1 = U.sum(1); e2 = (e1**2 - (U**2).sum(1))/2
        return 1 - e1 + e2 - np.prod(1-U, 1)
    chk(f"T13 n={nn}", bon, U)
x1, x2, x3 = sp.symbols('x1 x2 x3')
ident("T13 sigma_3", (1-(x1+x2+x3)+(x1*x2+x1*x3+x2*x3)) - (1-x1)*(1-x2)*(1-x3) - x1*x2*x3)
ident("T13 two nonzero exact", (1-x1)*(1-x2) - (1-(x1+x2)+x1*x2))

# T14: sum 1/((k+1)sqrt k) < 2 - 2/sqrt(n+1)
K = np.arange(1, 10**6+1, dtype=float)
terms = 1/((K+1)*np.sqrt(K)); cs = np.cumsum(terms)
true("T14 partial sums < 2-2/sqrt(n+1)", np.all(cs < 2 - 2/np.sqrt(K+1)))
true("T14 termwise", np.all(terms < 2/np.sqrt(K) - 2/np.sqrt(K+1)))
close("T14 limit about 1.86", round(cs[-1] + 2/math.sqrt(1e6), 2), 1.86)

# T15: exact telescope 9/10
k = sp.symbols('k', positive=True)
ident("T15 term", 1/((k+1)*sp.sqrt(k) + k*sp.sqrt(k+1)) - (1/sp.sqrt(k) - 1/sp.sqrt(k+1)))
close("T15 value", sum(1/((j+1)*math.sqrt(j) + j*math.sqrt(j+1)) for j in range(1, 100)), 0.9)

# T16: floor sum k^-1/4
S4 = math.fsum(j**-0.25 for j in range(1, 10**4+1))
true("T16 bounds", 1332 < 4/3*(10001**0.75 - 1) < S4 < 1333 and Fr(1) + Fr(4, 3)*999 == 1333, f"S={S4:.4f}")
close("T16 floor", math.floor(S4), 1332)
lo = 1.5*((10**6+1)**(2/3) - 1); hi = 1 + 1.5*(10**4 - 1)
true("T16 e2-a05 window contains 14999", lo < 14999 < hi, f"({lo:.3f},{hi:.3f})")

# T17: n! <= e sqrt(n) (n/e)^n
for nn in list(range(1, 200)) + [1000, 5000]:
    lhs = math.lgamma(nn+1); rhs = 1 + 0.5*math.log(nn) + nn*math.log(nn) - nn
    if not (lhs <= rhs + 1e-12): true(f"T17 n={nn}", False)
true("T17 n=1..199,1000,5000", True)
close("T17 equality n=1", math.e*1*(1/math.e), 1)
true("T17 trapezoid k=2", (math.log(1)+math.log(2))/2 < 2*math.log(2) - 1)

# T18: Bernoulli mixed signs
true("T18 counterexample", (1-1)*(1+3) < 1 - 1 + 3)
for nn in [2, 3, 5]:
    Wp = np.exp(rng.uniform(-6, 3, (N//4, nn))); Wn = -rng.uniform(0, 1, (N//4, nn))
    chk(f"T18 same sign + n={nn}", lambda *c: (lambda U: np.prod(1+U, 1) - 1 - U.sum(1))(np.column_stack(c)), Wp)
    chk(f"T18 same sign - n={nn}", lambda *c: (lambda U: np.prod(1+U, 1) - 1 - U.sum(1))(np.column_stack(c)), Wn)

# T19: Sylvester
xk = [2]
for _ in range(7): xk.append(xk[-1]**2 - xk[-1] + 1)
for nn in range(1, 8):
    s_ = sum(Fr(1, q) for q in xk[:nn])
    true(f"T19 n={nn}", s_ == 1 - Fr(1, xk[nn]-1) and s_ < 1)
ident("T19 identity", 1/(x**2-x+1-1) - (1/(x-1) - 1/x))

# T20: Fibonacci
Fb = [1, 1]
for _ in range(60): Fb.append(Fb[-1] + Fb[-2])
phi = (1+math.sqrt(5))/2
true("T20 F_n<=phi^(n-1)", all(Fb[i] <= phi**i * (1+1e-12) for i in range(60)))
true("T20 (3/2) holds n<=5", all(Fb[i] <= 1.5**i for i in range(5)))
true("T20 (3/2) fails n=6", Fb[5] == 8 and 8 > Fr(243, 32))
true("T20 step needs r^2>=r+1", Fr(9, 4) < Fr(5, 2))

# T21: sum a_k/S_k^2 < 1
for nn in [1, 3, 10, 50]:
    A = np.exp(rng.uniform(-8, 8, (N//20, nn)))
    Sk = 1 + np.cumsum(A, 1)
    v_ = (A/Sk**2).sum(1)
    true(f"T21 n={nn}", np.all(v_ < 1) and np.all(v_ <= 1 - 1/Sk[:, -1] + 1e-12))

# T22: sum 1/k^2 >= 3n/(2n+1)
S = Fr(0); ok = True
for k_ in range(1, 2001):
    S += Fr(1, k_*k_); ok = ok and S >= Fr(3*k_, 2*k_+1) and (k_ == 1 or S > Fr(3*k_, 2*k_+1))
true("T22 n<=2000, equality only n=1", ok)
ident("T22 increment", 3*(n+1)/(2*n+3) - 3*n/(2*n+1) - 3/((2*n+1)*(2*n+3)))
ident("T22 reduces", (2*n+1)*(2*n+3) - 3*(n+1)**2 - (n**2+2*n))

# ---- Olympiad problems (c2induction-o*) ----
from fractions import Fraction as _Fr
_m = sp.symbols('m', positive=True)
# O1 Poland 1995: S_n = 1-(2n-1)x_n exactly, and < 1
_x = _Fr(1, 2); _S = _Fr(1, 2); _ok = (_S == 1 - (2*1-1)*_x)
for _k in range(2, 400):
    _x = _x*_Fr(2*_k-3, 2*_k); _S += _x
    _ok = _ok and (_S == 1 - (2*_k-1)*_x) and _S < 1
true("O1 Poland1995 slack identity n<400", _ok)
ident("O1 step", (2*_m-1)*sp.Rational(1,1) - (2*_m+2)*(2*(_m+1)-3)/(2*(_m+1)))
# O2 APMO 1997
_S = sum(_Fr(1, k*(k+1)//2) for k in range(1, 10)); true("O2 S_9 = 2*9/10", _S == _Fr(18, 10))
_tot = sum(1/(2*k/(k+1)) for k in range(1, 1997)); _H = sum(1/k for k in range(1, 1997))
true("O2 sum > 1001", _tot > 1001, f"{_tot:.4f}"); close("O2 sum = 998+H/2", _tot, 998 + _H/2)
true("O2 H_1024 >= 6", sum(1/k for k in range(1, 1025)) >= 6)
# O3 Poland 1994: sample tuples with sum = prod, raise entries
_okc = True
for _n in [2, 3, 4, 5]:
    Z = np.exp(rng.uniform(-1.5, 1.5, (20000, _n-1)))
    _P = np.prod(Z, 1); _Sg = Z.sum(1); _m1 = _P > 1          # last entry t with S+t = P t  => t = S/(P-1)
    t_ = _Sg[_m1]/(_P[_m1]-1); A_ = np.column_stack([Z[_m1], t_])
    Bm = A_ + rng.exponential(1.0, A_.shape)*(rng.uniform(0, 1, A_.shape) < 0.6)
    _okc = _okc and np.allclose(A_.sum(1), np.prod(A_, 1)) and np.all(np.prod(Bm, 1) - Bm.sum(1) >= -1e-9*np.prod(Bm, 1))
true("O3 Poland1994 sum b <= prod b (samples)", _okc)
# O4 ISL 2015 A1: equality-case sequence and random admissible sequences
_okc = True
for _trial in range(2000):
    a_ = [math.exp(rng.uniform(-2, 2))]; s_ = a_[0]
    for k in range(1, 30):
        lo = k*a_[-1]/(a_[-1]**2 + k - 1); a_.append(lo*(1 + rng.exponential(0.3)*(rng.uniform() < 0.5))); s_ += a_[-1]
        if k >= 1 and s_ < (k+1) - 1e-9: _okc = False
true("O4 ISL2015A1 partial sums >= n", _okc)
A_ = sp.Symbol('A', positive=True)
ident("O4 inversion", (A_**2 + _m - 1)/(_m*A_) - (A_/_m + (_m-1)/(_m*A_)))
# O5 ISL 2001 A3
for _n in [1, 2, 5, 20]:
    X = reals(_n, 50000, 5); Sk = 1 + np.cumsum(X**2, 1)
    chk(f"O5 ISL2001A3 n={_n}", lambda *c: math.sqrt(_n) - (np.column_stack(c)/Sk).sum(1), X)
# O6 USAMO 1994: worst case s_k = sqrt k exactly, plus random admissible
for _n in [1, 2, 10, 200]:
    xk = np.sqrt(np.arange(1, _n+1)) - np.sqrt(np.arange(0, _n)); H = sum(1/k for k in range(1, _n+1))
    true(f"O6 USAMO1994 extremal n={_n}", (xk**2).sum() > H/4, f"{(xk**2).sum():.4f} > {H/4:.4f}")
    true(f"O6 abel bound n={_n}", (xk/np.sqrt(np.arange(1, _n+1))).sum() >= (1+H)/2 - 1e-12)
# O7 ISL 2021 A5
for _n in [2, 3, 6, 30]:
    X = rng.exponential(1.0, (50000, _n)); X[:5000, 0] *= 50; X = X/X.sum(1, keepdims=True)
    S0 = np.cumsum(X, 1) - X
    chk(f"O7 ISL2021A5 n={_n}", lambda *c: 1/3 - (X/(1-X)*S0**2).sum(1), X)
_s, _a = sp.symbols('s a_k', positive=True)
ident("O7 cube increment", ((_s+_a)**3 - _s**3)/3 - _a*(_s**2 + _s*_a + _a**2/3))
# O8 ISL 2020 A1
_N = sp.symbols('N', positive=True)
ident("O8 doubling step", (_N*(x-1)**2 + x)**2 - _N/2*(x**2-1)**2 - x**2 - _N*(_N-sp.Rational(1, 2))*(x-1)**4)
xx = np.concatenate([rng.uniform(-5, 5, 100000), 1 + 1e-3*rng.standard_normal(20000)])
for _k in [1, 2, 4, 8]:
    with np.errstate(all="ignore"):
        L = ((xx**(2*_k) + 1)/2)**(1/_k)
    true(f"O8 bound N={_k}", np.all(_k/2*(xx-1)**2 + xx - L >= -1e-9*np.maximum(1, L)))
    _xs = sp.symbols('xs', real=True)
    close(f"O8 L''(1)=N, N={_k}", sp.diff(((_xs**(2*_k)+1)/2)**sp.Rational(1, _k), _xs, 2).subs(_xs, 1), _k)
    _e = 1e-3; _x0 = 1 + _e
    true(f"O8 smaller constant fails N={_k}", (_k/2 - 0.01)*_e**2 + _x0 - ((_x0**(2*_k)+1)/2)**(1/_k) < 0)

finish()
