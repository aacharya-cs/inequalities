import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
import itertools
x, t, a, b, c, s, r, z = sp.symbols('x t a b c s r z', real=True)

def realroots_count(coeffs):
    p = sp.Poly(coeffs, x)
    return sum(1 for _ in sp.real_roots(p))

# T01: sum (r-1)^2 identity and answer
ident("T01 (x-1)^6 expansion", sp.expand((x-1)**6) - (x**6-6*x**5+15*x**4-20*x**3+15*x**2-6*x+1))
close("T01 sum r^2 = 36-30", 36-30, 6)
# random real-rooted sextics: sum (r-mean)^2 = sum r^2 - n m^2 >= 0, so e2 <= 15 when e1=6
R = rng.uniform(-5, 5, (50000, 6)); R = R - R.mean(1, keepdims=True) + 1
e2 = (R.sum(1)**2 - (R**2).sum(1)) / 2
true("T01 real roots, e1=6 => e2<=15", (e2 <= 15 + 1e-9).all())
# T02
ident("T02 (x-2)^4", sp.expand((x-2)**4) - (x**4-8*x**3+24*x**2-32*x+16))
P = rng.uniform(0.01, 10, (50000, 4))
e3 = sum(np.prod(np.delete(P, i, 1), 1) for i in range(4)); e4 = P.prod(1)
chk("T02 e3 >= 4 e4^(3/4)", lambda u: u, np.column_stack([e3 - 4*e4**0.75]))
# T03
ident("T03 (x-1)^4", sp.expand((x-1)**4) - (x**4-4*x**3+6*x**2-4*x+1))
true("T03 a=-4 real-rooted", realroots_count([1,-4,6,-4,1]) == 4)
true("T03 a=-3 not real-rooted", realroots_count([1,-3,6,-4,1]) < 4)
true("T03 a=-5 not real-rooted", realroots_count([1,-5,6,-4,1]) < 4)
# T04 brute force +-1 polynomials up to degree 9
found = []
for n in range(1, 10):
    for co in itertools.product([1, -1], repeat=n):
        cs = [1] + list(co)
        if realroots_count(cs) == n: found.append(tuple(cs))
want = {(1,1),(1,-1),(1,1,-1),(1,-1,-1),(1,1,-1,-1),(1,-1,-1,1)}
true("T04 +-1 real-rooted list (monic, deg<=9)", set(found) == want, str(found))
# T05
r5 = 1+sp.sqrt(6); s5 = 1-sp.sqrt(6)/3
Pq = sp.expand((x-r5)*(x-s5)**3)
ident("T05 x^3 coeff", Pq.coeff(x,3) + 4); ident("T05 x^2 coeff", Pq.coeff(x,2) - 2)
ident("T05 c", Pq.coeff(x,1) - (4-16*sp.sqrt(6)/9)); ident("T05 d", Pq.coeff(x,0) - (16*sp.sqrt(6)/9-sp.Rational(13,3)))
# sample: real roots with sum 4, sum sq 12 -> max <= 1+sqrt6
Y = rng.standard_normal((200000, 4)); Y -= Y.mean(1, keepdims=True); Y *= np.sqrt(8/(Y**2).sum(1, keepdims=True)); Y += 1
true("T05 sampled roots in [1-sqrt6, 1+sqrt6]", (Y.max(1) <= 1+math.sqrt(6)+1e-9).all() and (Y.min(1) >= 1-math.sqrt(6)-1e-9).all())
close("T05 sum sq", float(r5**2+3*s5**2), 12)
# T06
Y = rng.standard_normal((300000, 5)); Y -= Y.mean(1, keepdims=True); Y *= np.sqrt((15-5)/(Y**2).sum(1, keepdims=True)); Y += 1
true("T06 sampled max root <= 1+2sqrt2", (Y.max(1) <= 1+2*math.sqrt(2)+1e-9).all())
close("T06 extreme config sum sq", (1+2*math.sqrt(2))**2 + 4*(1-math.sqrt(2)/2)**2, 15)
true("T06 others positive", 1-math.sqrt(2)/2 > 0)
tt = 1.25+math.sqrt(105)/4; ss = 1.25-math.sqrt(105)/12
close("T06 zero config sum", tt+3*ss, 5); close("T06 zero config sumsq", tt*tt+3*ss*ss, 15); true("T06 s>0", ss > 0)
q = sp.Poly(sp.expand(x*(x-sp.Rational(5,4)-sp.sqrt(105)/4)*(x-sp.Rational(5,4)+sp.sqrt(105)/12)**3), x).all_coeffs()
ident("T06 zero config top coeffs", (q[1]+5)**2 + (q[2]-5)**2)
# T07
for n in range(2, 9):
    Y = rng.standard_normal((40000, n)); Y -= Y.mean(1, keepdims=True); Y *= np.sqrt(n/(Y**2).sum(1, keepdims=True))
    g = Y.max(1) - Y.min(1)
    true(f"T07 n={n} 2<=M-m<=sqrt(2n)", (g >= 2-1e-9).all() and (g <= math.sqrt(2*n)+1e-9).all())
    if n % 2 == 0:
        close(f"T07 n={n} (x^2-1)^(n/2) coeff", sp.Poly(sp.expand((x**2-1)**(n//2)), x).coeff_monomial(x**(n-2)), -n/2)
    close(f"T07 n={n} x^(n-2)(x^2-n/2) gap", 2*math.sqrt(n/2), math.sqrt(2*n))
# T08
for n in range(2, 7):
    S = np.exp(rng.uniform(-3, 3, (20000, n))); S /= np.prod(S, 1, keepdims=True)**(1/n)
    ok = True
    for j in range(1, n):
        ej = sum(np.prod(S[:, list(cmb)], 1) for cmb in itertools.combinations(range(n), j))
        ok &= (ej >= math.comb(n, j)*(1-1e-9)).all()
    true(f"T08 n={n} e_j >= C(n,j) when prod=1", ok)
# T09
for n in range(2, 8):
    S_ = np.exp(rng.uniform(-4, 4, (50000, n)))
    v = S_.sum(1)*np.prod(S_, 1)*(1/S_).sum(1) - n*n*np.prod(S_, 1)
    true(f"T09 n={n} a_(n-1)a_1 >= n^2 a_n a_0", (v >= -1e-9*np.abs(v).max()).all())
    co = np.poly(-S_[0]); true(f"T09 n={n} coefficient reading", abs(co[1]*co[-2] - S_[0].sum()*np.prod(S_[0])*(1/S_[0]).sum()) < 1e-6*abs(co[1]*co[-2]))
true("T09 counterexample x^3+x^2+x+1", 1*1 < 9*1 and realroots_count([1,1,1,1]) == 1)
# T10
xx, tt = sp.symbols('xx tt', positive=True)
ident("T10 factor identity", sp.expand((xx**2+s)*(tt**2+s) - (xx*tt+s)**2 - s*(xx-tt)**2))
def Pval(roots, v): return np.prod(v[:, None] + roots[None, :], 1)
roots = np.abs(rng.standard_normal(5))
X = np.exp(rng.uniform(-4, 4, (100000, 2)))
chk("T10 P(x)P(y)>=P(sqrt xy)^2", lambda u, v: Pval(roots, u)*Pval(roots, v) - Pval(roots, np.sqrt(u*v))**2, X)
# coefficient route for a non-real-rooted P: x^2+1
chk("T10 x^2+1 also (Cauchy route)", lambda u, v: (u*u+1)*(v*v+1) - (u*v+1)**2, X)
# T11
for n in range(1, 6):
    rt = np.abs(rng.standard_normal(n)); A = rt.sum()
    X1 = np.exp(rng.uniform(-5, 5, (50000, 1)))
    def f(u, rt=rt, A=A, n=n):
        Pu = np.prod(u[:, None]+rt, 1); dP = Pu*np.sum(1/(u[:, None]+rt), 1)
        return (n*u + A)*dP - n*n*Pu
    chk(f"T11 n={n}", f, X1)
# T12
rts = np.roots([1, 0, 0, -6, 1]); true("T12 roots in (1/7,2)", ((np.abs(rts) > 1/7) & (np.abs(rts) < 2)).all(), str(np.abs(rts)))
true("T12 1/2401+6/7<1", 1/2401 + 6/7 < 1)
Z = rng.uniform(-1, 1, (200000, 2)); Zc = Z[:, 0] + 1j*Z[:, 1]
Zin = Zc[np.abs(Zc) <= 1/7]; Zout = Zc*(2 + 10*rng.random(Zc.size))/np.maximum(np.abs(Zc), 1e-12)
true("T12 |z^4-6z|<1 inside", (np.abs(Zin**4 - 6*Zin) < 1).all())
true("T12 |z^4|>|6z-1| outside", (np.abs(Zout**4) > np.abs(6*Zout - 1)).all())
close("T12 balance outer", max(np.roots([1,0,0,-6,-1]).real), 1.86958757, 1e-6)
# T13
rts = np.roots([1, 2, 3, 10]); true("T13 roots in (1,4)", ((np.abs(rts) > 1) & (np.abs(rts) < 4)).all())
rts = np.roots([10, 3, 2, 1]); true("T13 reversed roots in (1/4,1)", ((np.abs(rts) > .25) & (np.abs(rts) < 1)).all())
close("T13 54/64", 2/4+3/16+10/64, 54/64)
# T14
okall = True
for _ in range(3000):
    n = int(rng.integers(1, 9)); co = (rng.standard_normal(n) + 1j*rng.standard_normal(n))*np.exp(rng.uniform(-3, 3, n))
    M = max(abs(co[k-1])**(1/k) for k in range(1, n+1))  # co[k-1] = a_{n-k}
    rts = np.roots(np.concatenate([[1], co]))
    okall &= (np.abs(rts) < 2*M*(1+1e-9)).all()
true("T14 |z|<2M random", okall)
close("T14 n=21 root near 2", max(abs(np.roots([1]+[-1]*21))), 1.9999995, 1e-6)
# T15
okall = True
for _ in range(3000):
    n = int(rng.integers(1, 12)); co = np.sort(rng.uniform(0.01, 5, n+1))[::-1]  # a0>=a1>=...>=an
    rts = np.roots(co[::-1]); okall &= (np.abs(rts) >= 1-1e-7).all()
true("T15 Enestrom-Kakeya random", okall)
true("T15 all-ones roots on circle", np.allclose(np.abs(np.roots([1]*7)), 1))
# T16
Y = rng.standard_normal((200000, 3)); Y = Y - Y.mean(1, keepdims=True) + 1/3
e2 = (Y.sum(1)**2 - (Y**2).sum(1))/2
true("T16 b = 3 + e2 <= 10/3", (3 + e2 <= 10/3 + 1e-12).all())
q = sp.Poly(sp.expand((x-3)*(x-sp.Rational(1,3))**3), x).all_coeffs(); true("T16 equality poly", q[1] == -4 and q[2] == sp.Rational(10, 3))
# T17
close("T17 sum r^2", (-1)**2 - 2*1, -1)
# T18
ident("T18 discriminant", sp.discriminant(x**3-6*x**2+b*x-8, x) + 4*(b-12)**2*(b+15))
ident("T18 (x+1)^2(x-8)", sp.expand((x+1)**2*(x-8)) - (x**3-6*x**2-15*x-8))
ident("T18 cubic in t", t**3-12*t**2+36*t-32 - (t-8)*(t-2)**2)
for bb in [12, -15, -16, -100]: true(f"T18 b={bb} real-rooted", realroots_count([1, -6, bb, -8]) == 3)
for bb in [11, 13, 0, -14]: true(f"T18 b={bb} not real-rooted", realroots_count([1, -6, bb, -8]) < 3)
# T19
okall = True
for n in range(1, 30):
    co = [1/math.factorial(k) for k in range(n, -1, -1)]
    okall &= (np.abs(np.roots(co)) > math.log(2)).all()
true("T19 roots of truncated exp outside |z|<=ln2", okall)
# T20
okall = True; mn = 1e9
for _ in range(20000):
    rr = rng.standard_normal(3)*np.exp(rng.uniform(-2, 2, 3)); rr = np.append(rr, 1/np.prod(rr))
    co = np.poly(rr); A_, B_, C_ = co[1], co[2], co[3]
    v = (B_-2)**2 + (A_-C_)**2; mn = min(mn, v)
true("T20 (b-2)^2+(a-c)^2 >= 16", mn >= 16*(1-1e-9), f"min {mn:.6f}")
for pp in [(x-1)**4, (x+1)**4, (x**2-1)**2]:
    q = sp.Poly(sp.expand(pp), x).all_coeffs(); close(f"T20 equality {pp}", (q[2]-2)**2 + (q[1]-q[3])**2, 16)
# ---- Olympiad problems ----
# o1 APMO 2003 P1
q = sp.Poly(sp.expand((x - sp.Rational(1, 2))**8), x).all_coeffs()
true("o1 (x-1/2)^8 coefficients", q[0] == 1 and q[1] == -4 and q[2] == 7 and q[8] == sp.Rational(1, 256))
R = rng.uniform(-3, 3, (100000, 8)); s1 = R.sum(1); s2 = (R**2).sum(1)
chk("o1 sum (r-mean)^2 = sum r^2 - n m^2 >= 0", lambda *r: s2 - s1**2/8, R)
# o2 All-Russian 1997
X = np.column_stack([rng.uniform(0, 3, 200000), rng.uniform(0, 3, 200000), rng.uniform(0, 3, 200000), rng.uniform(-4, 4, 200000), rng.uniform(-4, 4, 200000)])
X[:20000, 0] = 0; X[20000:40000, 1] = 0
pq = lambda al, be, ga, t: al*t*t + be*t + ga
chk("o2 p(x^2)p(y^2) - p(xy)^2 >= 0", lambda al, be, ga, u, v: pq(al, be, ga, u*u)*pq(al, be, ga, v*v) - pq(al, be, ga, u*v)**2, X)
close("o2 equality x=y", (pq(1, 2, 3, 1.7**2))**2 - pq(1, 2, 3, 1.7*1.7)**2, 0)
# o3 USAMO 2014 P1
ident("o3 prod(x_k^2+1) = (b-d-1)^2+(a-c)^2", sp.expand(sp.prod([(sp.Symbol(f'r{k}')**2 + 1) for k in range(4)]) -
      (lambda r: ((sum(r[i]*r[j] for i in range(4) for j in range(i+1, 4)) - r[0]*r[1]*r[2]*r[3] - 1)**2 + (-(sum(r)) + sum(r[i]*r[j]*r[k_] for i, j, k_ in itertools.combinations(range(4), 3)))**2))([sp.Symbol(f'r{k}') for k in range(4)])))
R = rng.uniform(-4, 6, (200000, 4)); e2 = sum(R[:, i]*R[:, j] for i, j in itertools.combinations(range(4), 2)); e4 = R.prod(1)
mask = (e2 - e4) >= 5
chk("o3 product >= 16 when b-d>=5", lambda *r: np.where(mask, np.prod(np.array(r)**2 + 1, 0) - 16, 0), R)
close("o3 equality (x-1)^4", 2**4, 16)
# o4 ISL 2010 A2
ident("o4 4a^3-a^4 = -(a-1)^4+6a^2-4a+1", 4*a**3 - a**4 - (-(a-1)**4 + 6*a**2 - 4*a + 1))
R = rng.standard_normal((300000, 4)); R = R - R.mean(1, keepdims=True); R = R*np.sqrt(3/(R**2).sum(1, keepdims=True)) + 1.5
true("o4 constraint sample", np.allclose(R.sum(1), 6) and np.allclose((R**2).sum(1), 12))
E = 4*(R**3).sum(1) - (R**4).sum(1)
true("o4 36 <= E <= 48", E.min() >= 36 - 1e-9 and E.max() <= 48 + 1e-9, f"[{E.min():.4f},{E.max():.4f}]")
f4 = lambda v: 4*sum(t**3 for t in v) - sum(t**4 for t in v)
true("o4 equality cases", f4((3, 1, 1, 1)) == 36 and f4((2, 2, 2, 0)) == 48)
# o5 Vietnam 1992
phi = (1 - math.sqrt(5))/2; ok = True
for deg in range(1, 15):
    for bits in itertools.product((0, 1), repeat=deg):
        if bits[-1] == 0: continue
        rts = np.roots(list(bits[::-1]) + [1])
        rr = rts[np.abs(rts.imag) < 1e-9].real
        ok &= bool((rr <= phi + 1e-9).all())
true("o5 no real root > (1-sqrt5)/2 (deg<=14)", ok)
true("o5 sharpness", 1 - 0.62/(1 - 0.62**2) < 0 and sum((-0.62)**k for k in range(1, 400, 2)) + 1 < 0)
# o6 ISL 1995 S4
from fractions import Fraction as Fr
ok = True
for n_ in range(1, 60):
    g = lambda t_: t_**n_*(2 - t_)
    u_ = 2 - Fr(1, 2**(n_ - 1)); v_ = 2 - Fr(1, 2**n_); ts = Fr(2*n_, n_ + 1)
    P = lambda t_: t_**n_ - sum(t_**j for j in range(n_))
    ok &= P(u_) <= 0 < P(v_) and u_ >= ts and g(u_) >= 1 > g(v_)
true("o6 P(u)<=0<P(v), u on decreasing branch (exact, n<60)", ok)
true("o6 auxiliary", all(2**n_ >= n_ + 1 and 2**(n_ - 1) >= n_ for n_ in range(1, 200)))
finish()
