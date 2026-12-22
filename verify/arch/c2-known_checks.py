"""Checks for chapters/arch/c2-known.tex and c2-known-sol.tex."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *

a, b, c, x, y, z, s, t, k, lam = sp.symbols('a b c x y z s t k lambda', positive=True)
P = pos3(); X3 = norm_sum(pos3(), 3); X1 = norm_prod(pos3()); Xs = norm_sq(pos3(), 3)

# T01
chk("T01 sum a^3/(b+c)^2 >= S/4", lambda a, b, c: a**3/(b+c)**2 + b**3/(c+a)**2 + c**3/(a+b)**2 - (a+b+c)/4, P)
chk("T01 AM-GM step", lambda a, b, c: a**3/(b+c)**2 + (b+c)/4 - 3*a/4, P)
close("T01 k=1/8 from equality", (sp.Rational(1, 4)/2), sp.Rational(1, 8))
for m in [2, 3, 4]:
    chk(f"T01 variation m={m}", lambda a, b, c: a**(m+1)/(b+c)**m + b**(m+1)/(c+a)**m + c**(m+1)/(a+b)**m - (a+b+c)/2**m, P)
close("T01 at equality", 3*1/4, 3/4)

# T02
chk("T02", lambda x, y, z: x**3/(y*z) + y**3/(z*x) + z**3/(x*y) - (x+y+z), P)
chk("T02 step", lambda x, y, z: x**3/(y*z) + y + z - 3*x, P)

# T03  abc=1: sum a^3/(b(c+1)) >= 3/2
chk("T03 abc=1", lambda a, b, c: a**3/(b*(c+1)) + b**3/(c*(a+1)) + c**3/(a*(b+1)) - 1.5, X1)
chk("T03 AM-GM step", lambda a, b, c: a**3/(b*(c+1)) + b/2 + (c+1)/4 - 1.5*a, P)
pp = sp.symbols('pp'); ident("T03 sum of added terms", sp.Rational(3,2)*pp - pp/2 - (pp+3)/4 - (3*pp-3)/4)
close("T03 equality", 3*(1/2), 1.5)

# T04
chk("T04 nested means", lambda a, b, c: 4/3*(a+b+c) - a - np.sqrt(a*b) - np.cbrt(a*b*c), np.vstack([P, nonneg3()]))
L = sp.symbols('L', positive=True)
true("T04 lambda=4 solves b=c", sp.solve(sp.Eq(sp.sqrt(L)/2 + sp.Rational(1, 3), L/3), L) == [4])
close("T04 coef a", 1 + sp.Rational(1, 4) + sp.Rational(1, 12), 4/3)
close("T04 equality (16,4,1)", 16 + 8 + 4, 4/3*21)
chk("T04 variation a+sqrt(ab)", lambda a, b, c: (1+math.sqrt(2))/2*(a+b) - a - np.sqrt(a*b), P)
close("T04 variation equality a=lambda b", (1+math.sqrt(2))**2 + (1+math.sqrt(2)), (1+math.sqrt(2))/2*((1+math.sqrt(2))**2+1))

# T05
U = rng.uniform(1e-6, 1-1e-6, N)
true("T05 min 3+2sqrt2", (2/U + 1/(1-U)).min() >= 3 + 2*math.sqrt(2) - 1e-9)
close("T05 value at a=2-sqrt2", 2/(2-math.sqrt(2)) + 1/(math.sqrt(2)-1), 3 + 2*math.sqrt(2))
ident("T05 expansion", (2/a + 1/b)*(a+b) - (3 + 2*b/a + a/b))

# T06
R = reals(3)
q = R[:, 0]*R[:, 1] + R[:, 1]*R[:, 2] + R[:, 2]*R[:, 0]
R = R[q > 1e-3] / np.sqrt(q[q > 1e-3])[:, None]
chk("T06 10x^2+10y^2+z^2>=4 (reals, q=1)", lambda x, y, z: 10*x*x + 10*y*y + z*z - 4, R)
ident("T06 sum of three", (2*x**2+2*y**2-4*x*y) + (8*x**2+z**2/2-4*x*z) + (8*y**2+z**2/2-4*y*z) - (10*x**2+10*y**2+z**2-4*(x*y+y*z+z*x)))
true("T06 alpha", sp.solve(2*L**2 + L - 10, L) == [2])
close("T06 equality value", (10+10+16)/9, 4); close("T06 constraint", 1/9 + 4/9 + 4/9, 1)

# T07
N3 = nonneg3()
chk("T07", lambda a, b, c: 2*(a*a+b*b+c*c) + a*b*c + 8 - 5*(a+b+c), N3)
ident("T07 after sign trick", (s**2 + s*(c-5) + 2*c**2 - 6*c + 8) - ((s + (c-5)/2)**2 + sp.Rational(7, 4)*(c-1)**2))
a_, b_, c_ = sp.symbols('a_ b_ c_', real=True)
ident("T07 reduction", (2*(a_**2+b_**2+c_**2) + (a_*c_+b_*c_-c_) + 8 - 5*(a_+b_+c_)) - ((a_+b_)**2 + (a_+b_)*(c_-5) + 2*c_**2 - 6*c_ + 8) - (a_-b_)**2)
true("T07 reals fail", 2*300 - 1000 + 8 == -392 and -392 < 50)

# T08
chk("T08", lambda a, b, c: a*a+b*b+c*c + 2*a*b*c + 3 - (1+a)*(1+b)*(1+c), N3)
ident("T08 reduction", (a_**2+b_**2+c_**2 + (a_*c_+b_*c_-c_) + 2 - (a_+b_+c_) - (a_*b_+b_*c_+c_*a_)) - ((c_-1)**2 + ((a_-b_)**2 + (a_-1)**2 + (b_-1)**2)/2))
ident("T08 expansion", (1+a)*(1+b)*(1+c) - (1 + (a+b+c) + (a*b+b*c+c*a) + a*b*c))

# T09
chk("T09 xyz=1", lambda x, y, z: x*x+y*y+z*z + x+y+z - 2*(x*y+y*z+z*x), X1)
ident("T09 factor", t**5 - t**3 - 2*t + 2 - (t-1)**2*(t**3 + 2*t**2 + 2*t + 2))

# T10
for nn in [2, 3, 5]:
    W = rng.dirichlet(np.ones(nn), N//4)
    chk(f"T10 n={nn}", lambda *c: (lambda W: np.exp(np.log(1+1/W).sum(1)) / (nn+1)**nn - 1)(np.column_stack(c)), W)
    chk(f"T10 variation (1/x-1) n={nn}", lambda *c: (lambda W: np.exp(np.log(1/W-1).sum(1)) / max(nn-1, 1)**nn - 1)(np.column_stack(c)), W) if nn > 2 else None
    W5 = W*2.5
    chk(f"T10 variation sum=s n={nn}", lambda *c: (lambda W: np.prod(1+1/W, 1) - (1+nn/2.5)**nn)(np.column_stack(c)), W5)
true("T10 tempting n=2 gives 8<9", 4/math.sqrt(0.25) == 8)

# T11
Y = pos3(); Y = Y * (rng.uniform(0.01, 1.5, (N, 1)) / Y.sum(1, keepdims=True))
chk("T11 S<=3/2", lambda a, b, c: a+b+c + 1/a+1/b+1/c - 7.5, Y)
close("T11 equality", 1.5 + 6, 7.5)

# T12
Z = norm_sq(pos3(), 1)
chk("T12", lambda a, b, c: a/(1-a*a) + b/(1-b*b) + c/(1-c*c) - 3*math.sqrt(3)/2, Z[(Z < 0.999999).all(1)])
chk("T12 a(1-a^2)<=2/(3sqrt3)", lambda a: 2/(3*math.sqrt(3)) - a*(1-a*a), rng.uniform(0, 1, (N, 1)))
close("T12 equality", 3*(1/math.sqrt(3))/(2/3), 3*math.sqrt(3)/2)

# T13  four variables, sum 4: sum a/(1+b^2) >= 2
X4 = norm_sum(pos(4), 4)
f13 = lambda a, b, c, d: a/(1+b*b) + b/(1+c*c) + c/(1+d*d) + d/(1+a*a) - 2
chk("T13 four variables", f13, X4)
chk("T13 step", lambda a, b: a/(1+b*b) - (a - a*b/2), pos(2))
d_ = sp.symbols('d_', positive=True)
ident("T13 leftover factors", a*b+b*c+c*d_+d_*a - (a+c)*(b+d_))
chk("T13 (a+c)(b+d)<=4", lambda a, b, c, d: 4-(a+c)*(b+d), X4)
close("T13 equality", f13(1,1,1,1), 0)
close("T13 n=5 leftover at (5/2,5/2,0,0,0)", 2.5*2.5, 25/4)
true("T13 n=5 method bound below centre value", 5-25/8 < 5/2)
close("T13 n=5 centre value", 5*(1/2), 2.5)

# T14  sum 1/(1+2a^2) >= 1 under a+b+c=3
chk("T14 sum >= 1", lambda a, b, c: 1/(1+2*a*a) + 1/(1+2*b*b) + 1/(1+2*c*c) - 1, X3)
ident("T14 tangent line", 1/(1+2*a**2) - (7-4*a)/9 - 2*(a-1)**2*(4*a+1)/(9*(1+2*a**2)))
true("T14 subtraction bound too weak", 3-3/math.sqrt(2) < 1)
ident("T14 no AM-GM tight at 1", 1+2*a**2-3*a - (2*a-1)*(a-1))
true("T14 1+2a^2-3a<0 at a=3/4", 1+2*0.5625-2.25 < 0)
close("T14 equality", 3/(1+2), 1)

# T15
chk("T15", lambda a, b, c: a/(1+b*c) + b/(1+c*a) + c/(1+a*b) - 1.5, X3)
chk("T15 step", lambda a, b, c: a/(1+b*c) - (a - a*(b+c)/4), P)

# T16
xs = np.exp(rng.uniform(-8, 8, N))
v = (xs*xs+1)/xs + xs/(xs*xs+1)
true("T16 min 5/2", v.min() >= 2.5 - 1e-12, f"min={v.min():.6f}")
close("T16 at x=1", 2 + 0.5, 2.5)
chk("T16 split", lambda t: t/4 + 1/t - 1, np.exp(rng.uniform(-9, 9, (N, 1))))

# T17
chk("T17", lambda a, b, c: a*a/(b+2*c) + b*b/(c+2*a) + c*c/(a+2*b) - (a+b+c)/3, P)
M = sp.Matrix([[-3, 1, 2], [2, -3, 1], [1, 2, -3]])
true("T17 linear system rank 2, kernel (1,1,1)", M.rank() == 2 and (M*sp.Matrix([1, 1, 1])).is_zero_matrix)

# T18
R = reals(3); R = R / np.sqrt((R**2).sum(1, keepdims=True))
chk("T18 xy+yz<=sqrt2/2", lambda x, y, z: math.sqrt(2)/2 - (x*y + y*z), R)
close("T18 equality", 0.5*math.sqrt(2)/2*2, math.sqrt(2)/2)
close("T18 on sphere", 0.25 + 0.5 + 0.25, 1)
ident("T18 squares", (x - y/sp.sqrt(2))**2 - (x**2 + y**2/2 - sp.sqrt(2)*x*y))

# T19
chk("T19", lambda a, b, c: a*a/(a+2*b*b) + b*b/(b+2*c*c) + c*c/(c+2*a*a) - 1, X3)
chk("T19 step", lambda a, b, c: a*a/(a+2*b*b) - (a - 2/3*(a*b)**(2/3)), P)
chk("T19 (ab)^(2/3)<=(2ab+1)/3", lambda a, b, c: (2*a*b+1)/3 - (a*b)**(2/3), P)

# T20
chk("T20", lambda a, b, c: a**3/(b+2*c) + b**3/(c+2*a) + c**3/(a+2*b) - 1, Xs)
ident("T20 sum a(b+2c)", a*(b+2*c) + b*(c+2*a) + c*(a+2*b) - 3*(a*b+b*c+c*a))

# ---- Olympiad problems (c2known-o*) ----
# O1 Baltic Way 1992
for _n in [1, 2, 4, 7]:
    Xn = pos(2*_n, 50000)
    chk(f"O1 Baltic1992 n={_n}", lambda *c: (1/(np.column_stack(c)[:, :_n]*np.column_stack(c)[:, _n:])).sum(1)
        - 4*_n**2/((np.column_stack(c)[:, :_n]+np.column_stack(c)[:, _n:])**2).sum(1), Xn)
close("O1 equality x=y=t", (1/(np.full(3, 2.0)**2)).sum() - 4*9/((np.full(3, 4.0))**2).sum(), 0)
# O2 Poland 1995 final: min = H_n under harmonic mean 1
for _n in [1, 2, 3, 5]:
    Y = np.exp(rng.uniform(-3, 3, (50000, _n))); Y = Y*((1/Y).mean(1, keepdims=True))      # harmonic mean 1
    k_ = np.arange(1, _n+1)
    H = sum(1/k for k in range(1, _n+1))
    chk(f"O2 Poland1995 n={_n}", lambda *c: (np.column_stack(c)**k_/k_).sum(1) - H, Y)
    true(f"O2 HM normalised n={_n}", np.allclose(_n/(1/Y).sum(1), 1))
    close(f"O2 min at x=1, n={_n}", (1.0/k_).sum(), H)
chk("O2 AM-GM step x^k/k >= x-(k-1)/k", lambda xx, kk: xx**np.round(kk)/np.round(kk) - xx + (np.round(kk)-1)/np.round(kk),
    np.column_stack([np.exp(rng.uniform(-3, 2, N)), rng.integers(1, 9, N).astype(float)]))
# O3 JBMO 2003
Xj = np.concatenate([rng.uniform(-1, 6, (N, 3)), -1 + 1e-6 + rng.uniform(0, 0.1, (N//4, 3))])
def jb(x, y, z): return (1+x*x)/(1+y+z*z) + (1+y*y)/(1+z+x*x) + (1+z*z)/(1+x+y*y) - 2
chk("O3 JBMO2003 x,y,z>-1", jb, Xj); close("O3 equality (1,1,1)", jb(1.0, 1.0, 1.0), 0)
ident("O3 sum p(q+2r)", a*(b+2*c) + b*(c+2*a) + c*(a+2*b) - 3*(a*b+b*c+c*a))
# O4 Balkan 2006
chk("O4 Balkan2006", lambda a, b, c: 1/(a*(b+1)) + 1/(b*(c+1)) + 1/(c*(a+1)) - 3/(1+a*b*c), P)
ident("O4 splitting", (1+a*b*c)/(a*(1+b)) + 1 - ((1+a)/(a*(1+b)) + b*(1+c)/(1+b)))
close("O4 equality (1,1,1)", 3*(1/(1*(1+1))) - 3/(1+1), 0)
# O5 APMO 2005
X8 = norm_prod(pos3(), 8.0)
def ap(a, b, c):
    return a*a/np.sqrt((1+a**3)*(1+b**3)) + b*b/np.sqrt((1+b**3)*(1+c**3)) + c*c/np.sqrt((1+c**3)*(1+a**3)) - 4/3
chk("O5 APMO2005 abc=8", ap, X8); close("O5 equality (2,2,2)", ap(2.0, 2.0, 2.0), 0)
ident("O5 lemma", (2+t**2)**2 - 4*(1+t**3) - t**2*(t-2)**2)
ident("O5 expansion", (2+a)*(2+b)*(2+c) - (8 + 4*(a+b+c) + 2*(a*b+b*c+c*a) + a*b*c))
# O6 ISL 2008 A5
X4 = norm_prod(pos(4, N), 1.0)
def isl08(a, b, c, d):
    S = a+b+c+d; Xr = a/b+b/c+c/d+d/a; Yr = b/a+c/b+d/c+a/d
    return np.where(S > Xr, Yr - S, 0.0)
_h = X4.sum(1) > (X4[:, 0]/X4[:, 1]+X4[:, 1]/X4[:, 2]+X4[:, 2]/X4[:, 3]+X4[:, 3]/X4[:, 0])
chk("O6 ISL2008A5 (S>X => Y>S)", isl08, X4[_h])
true("O6 hypothesis occurs in samples", np.sum(X4.sum(1) > (X4[:, 0]/X4[:, 1]+X4[:, 1]/X4[:, 2]+X4[:, 2]/X4[:, 3]+X4[:, 3]/X4[:, 0])) > 1000)
chk("O6 S <= 3X/4 + Y/4", lambda a, b, c, d: 0.75*(a/b+b/c+c/d+d/a) + 0.25*(b/a+c/b+d/c+a/d) - (a+b+c+d), X4)
_d = sp.symbols('d', positive=True)
ident("O6 exponent match", (a/b)**2*(b/c)*(a/_d) - a**3/(b*c*_d))
# O7 ISL 1996: s^s <= k^{s'}
_okc = True; _worst = 1e9
for _tr in range(3000):
    nn = int(rng.integers(1, 7)); av = rng.exponential(1.0, nn)*(rng.uniform(0, 1, nn) < 0.7)
    if av.sum() == 0: av[rng.integers(0, nn)] = 1.0
    i_ = np.arange(1, nn+1); phi = lambda xx: (av*xx**(-i_)).sum() - 1
    lo, hi = 1e-9, 1e9
    for _ in range(200):
        mid = math.sqrt(lo*hi); (lo, hi) = (mid, hi) if phi(mid) > 0 else (lo, mid)
    kroot = math.sqrt(lo*hi); s_ = av.sum(); s1 = (i_*av).sum()
    gap = s1*math.log(kroot) - s_*math.log(s_); _worst = min(_worst, gap)
    _okc = _okc and gap >= -1e-7
true("O7 ISL1996 s^s <= k^{s'} (log form)", _okc, f"min gap {_worst:.2e}")
# equality: single nonzero a_m
_m, _A = 3, 5.0; kk_ = _A**(1/_m); close("O7 equality single a_m", (_m*_A)*math.log(kk_) - _A*math.log(_A), 0)

finish()
