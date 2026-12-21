"""Chapter 4 (Applications and Mixed Problems): machine checks for every new example, exercise and problem.

Run: python3 verify/ch4_checks.py   (must end with "0 failed").
Integer and sequence claims are checked by exact computation over a range; inequalities by sampling;
identities with sympy; extrema with close().
"""
import sys, pathlib, itertools, math
from fractions import Fraction
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from vlib import *

sq, pi, e = np.sqrt, math.pi, math.e
P3 = pos3()
x_, y_, z_, a_, b_, c_, t_, p_ = sp.symbols('x y z a b c t p', real=True)

def simplex(n, N=N):
    X = pos(n, N); return X / X.sum(1, keepdims=True)

# =============================== Applications: examples ===============================
# Open box: V = x(a-2x)^2 <= 2a^3/27 at x=a/6 (figure uses a=6: max 16 at x=1)
xs = np.linspace(1e-6, 3 - 1e-6, 400001)
close("box: max x(6-2x)^2 = 16", (xs * (6 - 2 * xs) ** 2).max(), 16)
close("box: argmax x = 1", xs[np.argmax(xs * (6 - 2 * xs) ** 2)], 1, 1e-4)
A = rng.uniform(0.1, 10, N); X = rng.uniform(0, 1, N) * A / 2
chk("box: 2a^3/27 >= x(a-2x)^2", lambda a, x: 2 * a**3 / 27 - x * (a - 2 * x) ** 2, np.column_stack([A, X]))
# Can: S = 2 pi r^2 + 2V/r >= 3 (2 pi V^2)^(1/3), equality h = 2r
V = np.exp(rng.uniform(-3, 3, N)); r = np.exp(rng.uniform(-3, 3, N))
chk("can: S >= 3(2piV^2)^(1/3)", lambda V, r: 2 * pi * r * r + 2 * V / r - 3 * np.cbrt(2 * pi * V * V), np.column_stack([V, r]))
r0 = (1 / (2 * pi)) ** (1 / 3); h0 = 1 / (pi * r0 * r0)
close("can: equality h = 2r (V=1)", h0, 2 * r0)
# c4-fence: area x(L-2x) <= L^2/8 at x = L/4 (side parallel to wall L/2)
L = rng.uniform(0.1, 10, N); X = rng.uniform(0, 1, N) * L / 2
chk("c4-fence", lambda L, x: L * L / 8 - x * (L - 2 * x), np.column_stack([L, X]))
ident("c4-fence equality", (L_ := sp.Symbol('L')) / 4 * (L_ - L_ / 2) - L_**2 / 8)
# c4-linear: x+2y+3z=14 => x^2+y^2+z^2 >= 14 at (1,2,3)
R3 = reals(3); R3 = R3 + np.outer((14 - R3 @ [1, 2, 3]) / 14, [1, 2, 3])
chk("c4-linear: x^2+y^2+z^2 >= 14", lambda x, y, z: x*x + y*y + z*z - 14, R3)
close("c4-linear equality (1,2,3)", 1 + 4 + 9, 14)
# imo73 (existing): minimum 4/5 at a=-4/5, b=-2/5, root x=1
close("imo73: root x=1 at a=-4/5,b=-2/5", 1 - 0.8 - 0.4 - 0.8 + 1, 0, 1e-12)
close("imo73: a^2+b^2", 0.64 + 0.16, 0.8)
# c4-vieta: four positive roots, sum 8, product 16 => all 2 => a=24, b=-32
ident("c4-vieta (x-2)^4", sp.expand((x_ - 2) ** 4) - (x_**4 - 8 * x_**3 + 24 * x_**2 - 32 * x_ + 16))
chk("c4-vieta AM-GM: sum/4 >= prod^(1/4)", lambda a, b, c, d: (a + b + c + d) / 4 - (a * b * c * d) ** 0.25, pos(4))
# c4-newton: e1^2 >= 2n/(n-1) e2 for real roots (k=1 Newton);  n=5, e1=5, e2=11 violates
for n in (3, 4, 5, 6):
    R = reals(n)
    e1 = R.sum(1); e2 = (e1**2 - (R**2).sum(1)) / 2
    true(f"c4-newton k=1 real n={n}", np.all((n - 1) * e1**2 - 2 * n * e2 >= -1e-9 * (1 + e1**2)), "")
true("c4-newton: S1^2=1 < S2=11/10", Fraction(5, 5) ** 2 < Fraction(11, 10))
# c4-samuelson: a+b+c+d=6, sum squares 12 => d <= 3 ; general bound S/n + sqrt((n-1)(nQ-S^2))/n
for n in (3, 4, 5, 7):
    R = reals(n)
    S = R.sum(1); Q = (R**2).sum(1)
    bnd = S / n + np.sqrt((n - 1) * (n * Q - S * S)) / n
    true(f"c4-samuelson n={n}", np.all(R.max(1) <= bnd + 1e-9 * (1 + np.abs(bnd))), "")
close("c4-samuelson value", 6 / 4 + math.sqrt(3 * (4 * 12 - 36)) / 4, 3)
close("c4-samuelson equality (1,1,1,3)", 1 + 1 + 1 + 9, 12)
# recursion example (existing): a_1000 in (44,45)
a = 1.0
for n in range(1, 1000): a = a + 1 / a
true("recursion: 44 < a_1000 < 45", 44 < a < 45, f"a_1000={a:.4f}")
# harmonic (existing): ln(n+1) < H_n <= 1 + ln n
H = np.cumsum(1 / np.arange(1, 100001)); n = np.arange(1, 100001)
true("harmonic bounds", np.all(np.log(n + 1) < H) and np.all(H <= 1 + np.log(n) + 1e-12), "")
# c4-sqrtsum: floor(sum_{k<=10^6} 1/sqrt k) = 1998
k = np.arange(1, 10**6 + 1, dtype=float); S = math.fsum(1 / np.sqrt(k))
true("c4-sqrtsum floor = 1998", math.floor(S) == 1998, f"S={S:.6f}")
true("c4-sqrtsum bounds 2(sqrt(n+1)-1) < S < 2sqrt(n)-1", 2 * (math.sqrt(10**6 + 1) - 1) < S < 2 * 1000 - 1)
kk = np.arange(1, 10**6, dtype=float)
true("c4-sqrtsum termwise", np.all(2 * (np.sqrt(kk + 1) - np.sqrt(kk)) < 1 / np.sqrt(kk)) and
     np.all(1 / np.sqrt(kk[1:]) < 2 * (np.sqrt(kk[1:]) - np.sqrt(kk[1:] - 1))), "")
# c4-basel: sum 1/k^2 < 5/3
ident("c4-basel telescoping", 1 / (t_ - sp.Rational(1, 2)) - 1 / (t_ + sp.Rational(1, 2)) - 1 / (t_**2 - sp.Rational(1, 4)))
true("c4-basel partial sums < 5/3", np.all(np.cumsum(1 / k[:100000] ** 2) < 5 / 3), "")
# c4-factorial: n^(n/2) <= n! <= ((n+1)/2)^n; equality n<=2 (left), n=1 (right)
okL = okR = True; eqL = []; eqR = []
f = 1
for n in range(1, 301):
    f *= n
    if f * f < n**n: okL = False
    if f * f == n**n: eqL.append(n)
    if 2**n * f > (n + 1) ** n: okR = False
    if 2**n * f == (n + 1) ** n: eqR.append(n)
true("c4-factorial bounds n<=300", okL and okR and eqL == [1, 2] and eqR == [1], f"eqL={eqL}, eqR={eqR}")
ident("c4-factorial pairing k(n+1-k)-n", sp.expand(t_ * (x_ + 1 - t_) - x_ - (t_ - 1) * (x_ - t_)))
# c4-central: 4^n/(2 sqrt n) <= C(2n,n) <= 4^n/sqrt(3n+1); equality n=1 both
ok = True; eqs = []
for n in range(1, 601):
    C = math.comb(2 * n, n)
    if not (4 * n * C * C >= 16**n and (3 * n + 1) * C * C <= 16**n): ok = False
    if 4 * n * C * C == 16**n or (3 * n + 1) * C * C == 16**n: eqs.append(n)
true("c4-central bounds n<=600", ok and eqs == [1], f"eq at {eqs}")
ident("c4-central induction step (upper)", sp.expand((3*x_+1)*(2*x_+2)**2 - (2*x_+1)**2*(3*x_+4)) - x_)
ident("c4-central induction step (lower)", sp.expand((2*x_+1)**2 - 4*x_*(x_+1)) - 1)
# c4-divisors: d(n) < 2 sqrt n, sigma(n) >= d(n) sqrt n (equality n=1)
M = 20000
d = np.zeros(M + 1, dtype=np.int64); sig = np.zeros(M + 1, dtype=np.int64)
for i in range(1, M + 1):
    d[i::i] += 1; sig[i::i] += i
nn = np.arange(1, M + 1)
true("c4-divisors d(n)^2 < 4n", np.all(d[1:] ** 2 < 4 * nn), "")
true("c4-divisors sigma^2 >= d^2 n, eq only n=1", np.all(sig[1:] ** 2 >= d[1:] ** 2 * nn) and
     list(nn[sig[1:] ** 2 == d[1:] ** 2 * nn]) == [1], "")
# c4-primorial: prod_{p<=n} p < 4^n
M2 = 3000
isp = [True] * (M2 + 1); isp[0] = isp[1] = False
for i in range(2, M2 + 1):
    if isp[i]:
        for j in range(i * i, M2 + 1, i): isp[j] = False
prod = 1; ok = True
for n in range(1, M2 + 1):
    if isp[n]: prod *= n
    if not prod < 4**n: ok = False
true("c4-primorial n<=3000", ok, "")
ok = all(math.comb(2*m+1, m) <= 4**m and all(math.comb(2*m+1, m) % p == 0 for p in range(m+2, 2*m+2) if isp[p])
         for m in range(1, 400))
true("c4-primorial lemma C(2m+1,m)<=4^m, divisibility", ok, "")

# --- graphs by brute force
def graphs(n):
    E = list(itertools.combinations(range(n), 2))
    for mask in range(1 << len(E)):
        yield [E[i] for i in range(len(E)) if mask >> i & 1]
def adj(n, edges):
    A = [0] * n
    for u, v in edges: A[u] |= 1 << v; A[v] |= 1 << u
    return A
def tri_free(n, A): return all(not (A[u] & A[v]) for u in range(n) for v in range(n) if A[u] >> v & 1)
def c4_free(n, A): return all(bin(A[u] & A[v]).count('1') <= 1 for u in range(n) for v in range(u + 1, n))
def count_tri(n, A):
    return sum(bin(A[u] & A[v] & ~((1 << (v + 1)) - 1)).count('1') for u in range(n) for v in range(u + 1, n) if A[u] >> v & 1)
for n in range(2, 7):
    best_t = best_c = 0
    for G in graphs(n):
        A = adj(n, G)
        if len(G) > best_t and tri_free(n, A): best_t = len(G)
        if len(G) > best_c and c4_free(n, A): best_c = len(G)
    true(f"c4-mantel max triangle-free n={n} = n^2/4 floor", best_t == n * n // 4, f"{best_t}")
    true(f"c4-c4free n={n} <= n(1+sqrt(4n-3))/4", best_c <= n * (1 + math.sqrt(4 * n - 3)) / 4 + 1e-12,
         f"{best_c} <= {n*(1+math.sqrt(4*n-3))/4:.3f}")
# Mantel identity sum_{uv in E}(d(u)+d(v)) = sum d^2; Goodman-type bound (e4-12) on random graphs
ok_id = ok_tri = True
for trial in range(3000):
    n = int(rng.integers(3, 12)); pr = rng.uniform(0.1, 0.95)
    G = [(u, v) for u, v in itertools.combinations(range(n), 2) if rng.uniform() < pr]
    A = adj(n, G); deg = [bin(x).count('1') for x in A]
    if sum(deg[u] + deg[v] for u, v in G) != sum(x * x for x in deg): ok_id = False
    m = len(G); T = count_tri(n, A)
    if 3 * n * T < m * (4 * m - n * n): ok_tri = False
true("c4-mantel identity sum over edges = sum d^2", ok_id, "")
true("e4-12 T >= e(4e-n^2)/(3n)", ok_tri, "")
A33 = adj(6, [(i, j) for i in range(3) for j in range(3, 6)])
true("c4-mantel K33 extremal: 9 edges, triangle-free", tri_free(6, A33) and 9 == 36 // 4, "")
# c4-tournament: cyclic triangles <= n(n^2-1)/24, equality for regular tournaments (odd n)
for n in range(3, 7):
    E = list(itertools.combinations(range(n), 2)); best = 0
    for mask in range(1 << len(E)):
        s = [0] * n
        for i, (u, v) in enumerate(E):
            s[u if mask >> i & 1 else v] += 1
        cyc = math.comb(n, 3) - sum(math.comb(x, 2) for x in s)
        best = max(best, cyc)
    true(f"c4-tournament n={n}", best <= Fraction(n * (n * n - 1), 24) and (n % 2 == 0 or best == n * (n * n - 1) // 24), f"max {best}")
ident("c4-tournament algebra", sp.binomial(x_, 3).expand(func=True) - x_ * (x_ - 1) * (x_ - 3) / 8 - x_ * (x_**2 - 1) / 24)

# --- integrals (trapezoid on fine grid)
G = np.linspace(0, 1, 4001)
def integ(y, g=G): return np.trapezoid(y, g)
ok1 = ok2 = ok3 = ok4 = ok5 = True
for trial in range(400):
    co = rng.normal(size=5)
    fpos = np.exp(np.polyval(co, G))                         # positive
    if integ(fpos) * integ(1 / fpos) < 1 - 1e-9: ok1 = False   # c4-intcs on [0,1]
    finc = np.cumsum(np.abs(rng.normal(size=G.size)) ** 3); finc -= finc.mean()
    if integ(G * finc) < 0.5 * integ(finc) - 1e-9: ok2 = False  # c4-chebint
    g2 = np.cumsum(np.abs(rng.normal(size=G.size)))
    if integ(finc * g2) < integ(finc) * integ(g2) - 1e-9: ok3 = False  # Chebyshev integral (b-a=1)
    h = np.polyval(rng.normal(size=6), G); h -= integ(h)       # p41: int h = 0
    if integ(h * h) < 12 * integ(G * h) ** 2 - 1e-9: ok4 = False
    g = np.polyval(rng.normal(size=6), G)                     # e4-14: project onto int f = int x f = 1
    Mx = np.array([[integ(np.ones_like(G)), integ(G)], [integ(G), integ(G * G)]])
    al = np.linalg.solve(Mx, [1 - integ(g), 1 - integ(G * g)]); f4 = g + al[0] + al[1] * G
    if integ(f4 * f4) < 4 - 1e-6: ok5 = False
true("c4-intcs  int f int 1/f >= 1", ok1, ""); true("c4-chebint int x f >= int f /2", ok2, "")
true("Chebyshev integral form", ok3, ""); true("p41 int f^2 >= 12 (int x f)^2", ok4, ""); true("e4-14 int f^2 >= 4", ok5, "")
X = sp.Symbol('X')
ident("e4-14 equality f=6x-2", sp.integrate((6*X-2)**2, (X, 0, 1)) - 4 + sp.integrate(6*X-2, (X, 0, 1)) - 1 + sp.integrate(X*(6*X-2), (X, 0, 1)) - 1)
ident("p41 equality f=x-1/2", sp.integrate((X-sp.Rational(1,2))**2, (X, 0, 1)) - 12 * sp.integrate(X*(X-sp.Rational(1,2)), (X, 0, 1))**2)
close("c4-intcs e-example (e-1)^2/e >= 1", (e - 1) ** 2 / e, 1.0861613, 1e-6)
# c4-hh Hermite-Hadamard on several convex functions, c4-logmean GM < L < AM
for name, fn in [("exp", np.exp), ("x^2", np.square), ("1/x", lambda u: 1 / u), ("xlnx", lambda u: u * np.log(u))]:
    ok = True
    for trial in range(300):
        lo, hi = np.sort(rng.uniform(0.1, 4, 2))
        if hi - lo < 1e-3: continue
        g = np.linspace(lo, hi, 2001); mean = np.trapezoid(fn(g), g) / (hi - lo)
        if not (fn((lo + hi) / 2) <= mean + 1e-9 and mean <= (fn(lo) + fn(hi)) / 2 + 1e-9): ok = False
    true(f"c4-hh Hermite-Hadamard {name}", ok, "")
P2 = pos(2); P2 = P2[np.abs(np.log(P2[:, 0] / P2[:, 1])) > 1e-6]
chk("c4-logmean L >= GM", lambda a, b: (b - a) / (np.log(b) - np.log(a)) - np.sqrt(a * b), P2)
chk("c4-logmean AM >= L", lambda a, b: (a + b) / 2 - (b - a) / (np.log(b) - np.log(a)), P2)
# probability: c4-amgm-jensen, c4-speed (HM <= AM), c4-collision sum p^2 >= 1/n
for n in (2, 3, 5, 8):
    W = simplex(n); Xv = pos(n)
    chk(f"c4-amgm-jensen weighted n={n}", lambda *cols: (W * Xv).sum(1) - np.exp((W * np.log(Xv)).sum(1)), np.zeros((N, 1)))
    chk(f"c4-speed sum w/v >= 1/sum w v n={n}", lambda *cols: (W / Xv).sum(1) - 1 / (W * Xv).sum(1), np.zeros((N, 1)))
    chk(f"c4-collision sum p^2 >= 1/n n={n}", lambda *cols: (W**2).sum(1) - 1 / n, np.zeros((N, 1)))
close("c4-speed 40/60 average", 2 / (1 / 40 + 1 / 60), 48)
close("c4-collision birthday 23 people", 1 - np.prod([(365 - i) / 365 for i in range(23)]), 0.5072972, 1e-6)

# =============================== Exercises ===============================
chk("e4-01 xy <= 2R^2 on x^2+y^2=4R^2", lambda x, y: (x*x + y*y) / 2 - x * y, pos(2))
xx = np.linspace(1e-6, 10 - 1e-6, 1000001); vals = xx**2 * (10 - xx) ** 3
close("e4-02 max x^2 y^3 = 3456", vals.max(), 3456); close("e4-02 at x=4", xx[vals.argmax()], 4, 1e-4)
Pw = np.exp(rng.uniform(-4, 4, N)); rr = rng.uniform(0, 1, N) * Pw / (2 + pi)
chk("e4-03 window A <= P^2/(2(4+pi))", lambda P, r: P * P / (2 * (4 + pi)) - (P * r - (2 + pi / 2) * r * r), np.column_stack([Pw, rr]))
close("e4-03 h = r", (1 - (2 + pi) / (4 + pi)) / 2, 1 / (4 + pi))
T = triangles()
def heron(a, b, c):
    s = (a + b + c) / 2; return np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 0))
chk("e4-04 area <= s^2/(3 sqrt3)", lambda a, b, c: ((a + b + c) / 2) ** 2 / (3 * math.sqrt(3)) - heron(a, b, c), T)
true("e4-05 x^3-x^2+x-c: e1^2=1 < 3e2=3", 1 < 3, "")
R4 = reals(4); s1 = R4.sum(1); s2 = (s1**2 - (R4**2).sum(1)) / 2
true("e4-06 3a^2 >= 8b for four real roots", np.all(3 * s1**2 - 8 * s2 >= -1e-9 * (1 + s1**2)), "")
ok = True
for trial in range(20000):
    n = int(rng.integers(1, 9)); co = rng.normal(size=n) * np.exp(rng.uniform(-3, 3))
    if n > 1 and rng.uniform() < 0.3: co[rng.integers(0, n)] = 0
    roots = np.roots(np.concatenate([[1.0], co]))
    if roots.size and np.abs(roots).max() >= 1 + np.abs(co).max() - 1e-9: ok = False
true("e4-07 Cauchy root bound", ok, "")
cs = np.cumsum(1 / k[:100000] ** 2)
true("e4-08 sum 1/k^2 < 2-1/n (n>=2)", np.all(cs[1:] < 2 - 1 / k[1:100000]), "")
xq = Fraction(1, 2); ok = xq == Fraction(1, 2)
for n in range(1, 18):
    if n >= 2 and not xq < Fraction(1, n + 1): ok = False
    xq = xq - xq * xq
xf = 0.5
for n in range(1, 200000):
    if n >= 2 and not xf < 1 / (n + 1): ok = False
    xf = xf - xf * xf
true("e4-09 x_n <= 1/(n+1), equality n=1", ok, "")
true("e4-10 sigma(n) <= n(1+ln n), eq only n=1", np.all(sig[1:] <= nn * (1 + np.log(nn)) + 1e-9) and
     list(nn[np.abs(sig[1:] - nn * (1 + np.log(nn))) < 1e-9]) == [1], "")
phi = np.arange(M + 1, dtype=np.int64)
for p in range(2, M + 1):
    if phi[p] == p:
        phi[p::p] -= phi[p::p] // p
true("e4-11 phi(n)^2 >= n/2, equality only n=2", np.all(2 * phi[1:] ** 2 >= nn) and list(nn[2 * phi[1:] ** 2 == nn]) == [2], "")
close("e4-13 int_0^{pi/2} x sin x = 1", sp.integrate(X * sp.sin(X), (X, 0, sp.pi / 2)), 1)
true("e4-13 1 >= pi/4", 1 >= pi / 4)
Xg = np.exp(rng.uniform(1e-9, 6, N)) + 1e-12
chk("e4-15 ln x > 2(x-1)/(x+1)", lambda x: np.log(x) - 2 * (x - 1) / (x + 1), Xg[:, None])
chk("e4-15 ln x < (x-1)/sqrt x", lambda x: (x - 1) / np.sqrt(x) - np.log(x), Xg[:, None])
close("e4-16 die GM = 720^(1/6)", 720 ** (1 / 6), 2.9938, 1e-4); true("e4-16 GM < 3.5", 720 ** (1 / 6) < 3.5)

# =============================== Problems P24-P60 ===============================
R1 = reals(1)
ident("p24 SOS", (x_**2 - sp.Rational(1, 2))**2 + (x_ - sp.Rational(1, 2))**2 - (x_**4 - x_ + sp.Rational(1, 2)))
chk("p24 x^4-x+1/2 > 0", lambda x: x**4 - x + 0.5 - 0.02, R1)
ok = True
for trial in range(20000):
    n = int(rng.integers(2, 8)); xs_ = np.sort(rng.normal(size=n))[::-1]; ys_ = np.sort(rng.normal(size=n))[::-1]
    zs_ = rng.permutation(ys_)
    if ((xs_ - ys_) ** 2).sum() > ((xs_ - zs_) ** 2).sum() + 1e-12: ok = False
true("p25 IMO 1975", ok, "")
ok = True
for trial in range(20000):
    n = int(rng.integers(1, 8)); aa = np.exp(rng.uniform(-4, 4, n)); bb = np.exp(rng.uniform(-4, 4, n)); bb *= aa.sum() / bb.sum()
    if (aa**2 / (aa + bb)).sum() < aa.sum() / 2 - 1e-12 * aa.sum(): ok = False
true("p26 APMO 1991", ok, "")
# p27 (new): open box, xyh = 32, area xy + 2xh + 2yh >= 48 at x=y=4, h=2
Bx = pos(2); Bh = 32 / Bx.prod(1)
chk("p27 open box area >= 48", lambda x, y, h: x*y + 2*x*h + 2*y*h - 48, np.column_stack([Bx, Bh]))
close("p27 equality (4,4,2)", 4*4 + 2*4*2 + 2*4*2, 48); close("p27 volume 4*4*2", 4*4*2, 32)
U = rng.uniform(0, 2, N)
chk("p28 a+b=2: a^2b^2(a^2+b^2) <= 2", lambda a: 2 - a*a*(2-a)**2*(a*a+(2-a)**2), U[:, None])
ident("p28 factor", 1 - 2*p_**2 + p_**3 - (1 - p_)*(1 + p_ - p_**2))
R3 = reals(3); R3 = R3 + ((1 - R3.sum(1)) / 3)[:, None]
chk("p29 x+y+z=1: x^2+2y^2+3z^2 >= 6/11", lambda x, y, z: x*x + 2*y*y + 3*z*z - 6/11, R3)
close("p29 equality (6,3,2)/11", (36 + 2*9 + 3*4) / 121, 6/11)
ok = True
for trial in range(20000):
    n = int(rng.integers(1, 7)); v = rng.uniform(0, 1, n); w = rng.dirichlet(np.ones(n))
    m = (w * v).sum()
    if (w * v * v).sum() - m * m > 0.25 + 1e-12: ok = False
true("p30 Var X <= 1/4 on [0,1]", ok, "")
cs = np.cumsum(np.sqrt(k[:100000])); kn = k[:100000]
true("p31 (2/3)n^1.5 < sum sqrt k < (2/3)(n+1)^1.5", np.all(cs > 2/3 * kn**1.5) and np.all(cs < 2/3 * (kn + 1)**1.5), "")
P4 = pos(4)
chk("p32 IMO 1974: S > 1", lambda a,b,c,d: a/(a+b+d)+b/(a+b+c)+c/(b+c+d)+d/(a+c+d)-1, P4)
chk("p32 IMO 1974: S < 2", lambda a,b,c,d: 2-(a/(a+b+d)+b/(a+b+c)+c/(b+c+d)+d/(a+c+d)), P4)
S4 = lambda a,b,c,d: a/(a+b+d)+b/(a+b+c)+c/(b+c+d)+d/(a+c+d)
close("p32 limit 1", S4(1e-9, 1e-9, 1, 1), 1, 1e-6); close("p32 limit 2", S4(1, 1e-9, 1, 1e-9), 2, 1e-6)
xj = np.linspace(1e-6, pi/2 - 1e-6, 100001)
true("p33 Jordan sin x > 2x/pi", np.all(np.sin(xj) > 2 * xj / pi), "")
P33 = norm_sum(P3, 3)
chk("p34 sum 1/(a^2+b+c) <= 1", lambda a,b,c: 1 - (1/(a*a+b+c) + 1/(b*b+c+a) + 1/(c*c+a+b)), P33)
chk("p34 CS step", lambda a,b,c: (a*a+b+c)*(1+b+c) - (a+b+c)**2, P3)
chk("p35 sum a/(1+b^2) >= 3/2", lambda a,b,c: a/(1+b*b) + b/(1+c*c) + c/(1+a*a) - 1.5, P33)
Psq = norm_sq(P3, 3)
chk("p36 sum 1/(2-a) >= 3 on sum a^2 = 3", lambda a,b,c: 1/(2-a) + 1/(2-b) + 1/(2-c) - 3, Psq)
ident("p36 tangent", 2 - (1 + a_**2) * (2 - a_) - a_ * (a_ - 1)**2)
true("p37 sum k^-1.5 < 3", np.cumsum(k ** -1.5)[-1] < 3, f"{np.cumsum(k**-1.5)[-1]:.5f}")
chk("p37 termwise", lambda u: 2 * (1 / np.sqrt(u - 1) - 1 / np.sqrt(u)) - u ** -1.5, (k[1:100000])[:, None])
lg = np.array([math.lgamma(n + 1) for n in range(1, 2001)]); n2 = np.arange(1, 2001)
base = n2 * np.log(n2) - n2
true("p38 (n/e)^n < n!", np.all(lg > base), "")
true("p38 n! <= e n (n/e)^n, equality n=1", np.all(lg <= 1 + np.log(n2) + base + 1e-12) and abs(lg[0] - (1 + 0 + base[0])) < 1e-12, "")
for n in (2, 3, 5, 8):
    Pp = norm_prod(pos(n))
    chk(f"p39 prod(2+r) >= 3^n, prod r = 1 (n={n})", lambda *r: np.prod([2 + c for c in r], axis=0) / 3**n - 1, Pp)
# p40 (new, USAMO 1998): sum tan(a_i - pi/4) >= n-1  =>  prod tan a_i >= n^(n+1); equality all tan a_i = n
for n in (1, 2, 3, 5):
    Y = rng.uniform(-1, 1, (N, n + 1)) * rng.uniform(0, 1, (N, 1)) ** 0.2
    Y = Y[Y.sum(1) >= n - 1]
    if len(Y) < 1000:  # push samples into the constraint region
        Y = 1 - (1 - (n - 1) / (n + 1)) * simplex(n + 1) * (n + 1) * rng.uniform(0.02, 1, (N, 1))
        Y = Y[(Y > -1).all(1) & (Y < 1).all(1) & (Y.sum(1) >= n - 1)]
    true(f"p40 samples in region n={n}", len(Y) > 500, f"{len(Y)}")
    chk(f"p40 USAMO 1998 n={n}", lambda *y: np.sum([np.log((1 + c) / (1 - c)) for c in y], axis=0) - (n + 1) * math.log(n), Y)
for n in (2, 3, 5):
    y0 = (n - 1) / (n + 1); close(f"p40 equality tan a = n (n={n})", (1 + y0) / (1 - y0), n)
ident("p40 tan(u + pi/4) = (1+tan u)/(1-tan u)", sp.expand_trig(sp.tan(t_ + sp.pi / 4)) - (1 + sp.tan(t_)) / (1 - sp.tan(t_)))
true("p42 bound 7*6/(3*2) = 7 (Fano)", 7 * 6 // (3 * 2) == 7, "")
fano = [{0,1,2},{0,3,4},{0,5,6},{1,3,5},{1,4,6},{2,3,6},{2,4,5}]
true("p42 Fano lines meet in exactly one point", all(len(A & B) == 1 for A, B in itertools.combinations(fano, 2)), "")
trip = list(itertools.combinations(range(6), 3)); best = 0
for r_ in range(1, 6):
    for fam in itertools.combinations(trip, r_):
        if all(len(set(A) & set(B)) <= 1 for A, B in itertools.combinations(fam, 2)): best = max(best, r_)
true("p42 n=6,k=3: max family <= 30/6 = 5", best <= 5, f"max {best}")
ok = True
for n in range(2, 9):
    Xb = rng.uniform(0, 1, (20000, n)); Xb[:5000] = np.round(Xb[:5000])
    s = sum(np.abs(Xb[:, i] - Xb[:, j]) for i in range(n) for j in range(i + 1, n))
    if s.max() > n * n // 4 + 1e-12: ok = False
    v = np.array([0] * (n // 2) + [1] * (n - n // 2))
    if sum(abs(v[i] - v[j]) for i in range(n) for j in range(i + 1, n)) != n * n // 4: ok = False
true("p43 sum|xi-xj| <= floor(n^2/4), attained", ok, "")
Pa = norm_prod(P3)
chk("p44 abc=1: sum 1/(a^2+2b^2+3) <= 1/2", lambda a,b,c: 0.5 - (1/(a*a+2*b*b+3) + 1/(b*b+2*c*c+3) + 1/(c*c+2*a*a+3)), Pa)
ident("p44 identity sum 1/(ab+b+1) = 1", (lambda c: 1/(a_*b_+b_+1) + 1/(b_*c+c+1) + 1/(c*a_+a_+1) - 1)(1/(a_*b_)))
chk("p46 APMO 1998", lambda a,b,c: (1+a/b)*(1+b/c)*(1+c/a) - 2*(1 + (a+b+c)/np.cbrt(a*b*c)), P3)
P2b = pos(2)
chk("p47 x^2/y + 4y >= 4x", lambda x, y: x*x/y + 4*y - 4*x, P2b)
close("p47 (b) partial sums 4(1-2^-n) < 4", sum(2.0**(2-kk) for kk in range(1, 60)), 4, 1e-12)
ok = True
for trial in range(300):
    seq = np.concatenate([[1.0], np.cumprod(rng.uniform(0.3, 1.0, 400))])
    sums = np.cumsum(seq[:-1]**2 / seq[1:])
    if not np.all(sums >= 4 - 4 * seq[1:] - 1e-12): ok = False
true("p47 telescoped bound >= 4-4x_n", ok, "")
ok = True
for trial in range(3000):
    a0 = int(rng.integers(1, 200))
    seq = np.concatenate([[a0], a0 + np.cumsum(rng.integers(1, 30, 400))]).astype(np.int64)
    cnt = 0
    for n in range(1, 399):
        Sn = seq[:n + 1].sum()
        if seq[n] * n < Sn <= seq[n + 1] * n: cnt += 1
    if cnt != 1: ok = False
true("p48 IMO 2014 unique n", ok, "")
# p49 (new): L_{2m+1} >= 4^m (equality m=0 only), L_n >= 2^(n-2); integral identity
Ls = [1]
for n in range(1, 400): Ls.append(math.lcm(Ls[-1], n))   # Ls[n] = lcm(1..n)
true("p49 L_{2m+1} >= 4^m, equality only m=0", all(Ls[2*m+1] >= 4**m for m in range(0, 199)) and
     Ls[1] == 1 and all(Ls[2*m+1] > 4**m for m in range(1, 199)), "")
true("p49 L_n >= 2^(n-2)", all(Ls[n] * 4 >= 2**n for n in range(1, 400)), "")
true("p49 sharper L_{2m+1} >= (2m+1)C(2m,m)", all(Ls[2*m+1] >= (2*m+1) * math.comb(2*m, m) for m in range(0, 199)), "")
mS = sp.Symbol('m')
for m in range(0, 9):
    Ival = sp.integrate(x_**m * (1 - x_)**m, (x_, 0, 1))
    ok = (Ival == sum((-1)**k * sp.binomial(m, k) / sp.Integer(m + k + 1) for k in range(m + 1))
          and Ival == sp.factorial(m)**2 / sp.factorial(2*m + 1) and Ival <= sp.Rational(1, 4**m) and (Ls[2*m+1] * Ival).is_integer)
    true(f"p49 integral identities m={m}", ok, str(Ival))
def f88(x): return sum(kk / (x - kk) for kk in range(1, 71))
roots = []
for kk in range(1, 71):
    lo, hi = kk + 1e-12, (kk + 1 - 1e-12 if kk < 70 else 1e7)
    for _ in range(200):
        mid = (lo + hi) / 2
        if f88(mid) >= 1.25: lo = mid
        else: hi = mid
    roots.append(lo)
close("p50 IMO 1988 total length", sum(r - kk for r, kk in zip(roots, range(1, 71))), 1988, 1e-8)
close("p50 sum of roots 4473", sum(roots), 4473, 1e-8)
ok = True
for n in range(2, 8):
    Xn = pos(n, 50000); Xn[:5000, 2:] = 0
    s = Xn.sum(1)
    lhs = sum(Xn[:, i] * Xn[:, j] * (Xn[:, i]**2 + Xn[:, j]**2) for i in range(n) for j in range(i + 1, n))
    if np.any(lhs > s**4 / 8 * (1 + 1e-9)): ok = False
true("p51 IMO 1999 C=1/8", ok, ""); close("p51 equality (1,1,0..)", 1*1*(1+1), 2**4/8)
ident("p52 SOS", 2*(a_**2+b_**2+c_**2)**2 - 6*(a_**3*b_+b_**3*c_+c_**3*a_) - ((a_*a_-2*a_*b_+b_*c_-c_*c_+c_*a_)**2 +
      (b_*b_-2*b_*c_+c_*a_-a_*a_+a_*b_)**2 + (c_*c_-2*c_*a_+a_*b_-b_*b_+b_*c_)**2))
chk("p52 (a^2+b^2+c^2)^2 >= 3(a^3b+b^3c+c^3a), reals", lambda a,b,c: ((a*a+b*b+c*c)**2 - 3*(a**3*b+b**3*c+c**3*a)) / (a*a+b*b+c*c)**2, reals(3))
sv = [math.sin(4*pi/7)**2, math.sin(2*pi/7)**2, math.sin(pi/7)**2]
close("p52 second equality case", (sv[0]**2+sv[1]**2+sv[2]**2)**2 - 3*(sv[0]**3*sv[1]+sv[1]**3*sv[2]+sv[2]**3*sv[0]), 0, 1e-12)
ok = True
for trial in range(5000):
    n = int(rng.integers(1, 40)); aa = np.exp(rng.uniform(-5, 5, n)) if trial % 2 else 1 / np.arange(1, n + 1)
    gm = np.exp(np.cumsum(np.log(aa)) / np.arange(1, n + 1))
    if not gm.sum() < e * aa.sum(): ok = False
true("p53 Carleman finite", ok, "")
true("p53 (k+1)^k/k! < e^k", all(k_ * math.log(k_ + 1) - math.lgamma(k_ + 1) < k_ for k_ in range(1, 3000)), "")
# p54 unit distances: triangular-lattice patches
ok = True
for R_ in range(1, 7):
    pts = [(i + j / 2, j * math.sqrt(3) / 2) for i in range(-R_, R_ + 1) for j in range(-R_, R_ + 1) if abs(i + j) <= R_]
    n = len(pts); ecount = sum(1 for p, q in itertools.combinations(pts, 2) if abs(math.dist(p, q) - 1) < 1e-9)
    if ecount > n * (1 + math.sqrt(8 * n - 7)) / 4: ok = False
true("p54 unit-distance bound on lattice patches", ok, "")
t = sp.Symbol('t', positive=True); n_ = sp.Symbol('n', positive=True)
ident("p54 root of t(t-1)=2(n-1)", ((1 + sp.sqrt(8*n_ - 7))/2) * ((1 + sp.sqrt(8*n_ - 7))/2 - 1) - 2*(n_ - 1))
ident("c4-c4free root of t(t-1)=n-1", ((1 + sp.sqrt(4*n_ - 3))/2) * ((1 + sp.sqrt(4*n_ - 3))/2 - 1) - (n_ - 1))
for n in (2, 3, 4):
    best = 0
    for mask in range(1 << (n * n)):
        rows = [(mask >> (n * i)) & ((1 << n) - 1) for i in range(n)]
        if all(bin(rows[i] & rows[j]).count('1') <= 1 for i in range(n) for j in range(i + 1, n)):
            best = max(best, bin(mask).count('1'))
    true(f"p55 Zarankiewicz n={n}", best <= n * (1 + math.sqrt(4 * n - 3)) / 2 + 1e-12, f"max {best}")
rows = [sum(1 << p for p in L) for L in fano]
true("p55 Fano incidence: 21 ones, no rectangle, = bound", sum(bin(r).count('1') for r in rows) == 21 == 7 * (1 + 5) // 2
     and all(bin(rows[i] & rows[j]).count('1') <= 1 for i in range(7) for j in range(i + 1, 7)), "")
AB = rng.uniform(0, 2, (N, 2)); AB = AB[(AB**2).sum(1) <= 4]
cc = (-AB[:, 0]*AB[:, 1] + np.sqrt((AB[:, 0]*AB[:, 1])**2 - 4*((AB**2).sum(1) - 4))) / 2
U3 = np.column_stack([AB, cc])
chk("p56 USAMO 2001 lower", lambda a,b,c: a*b+b*c+c*a-a*b*c, U3)
chk("p56 USAMO 2001 upper", lambda a,b,c: 2-(a*b+b*c+c*a-a*b*c), U3)
true("p56 constraint", np.allclose((U3**2).sum(1) + U3.prod(1), 4), "")
for nm, (a, b, c), want in [("(1,1,1)", (1, 1, 1), 2), ("(r2,r2,0)", (math.sqrt(2), math.sqrt(2), 0), 2), ("(2,0,0)", (2, 0, 0), 0)]:
    close(f"p56 equality {nm}", a*b+b*c+c*a-a*b*c, want)
ok = True
for trial in range(20000):
    n = int(rng.integers(2, 9)); xv = np.sort(rng.normal(size=n))
    D = np.abs(xv[:, None] - xv[None, :])
    if D.sum() ** 2 > 2 * (n * n - 1) / 3 * (D**2).sum() * (1 + 1e-12): ok = False
xv = np.arange(7) * 1.3 + 0.2; D = np.abs(xv[:, None] - xv[None, :])
true("p57 IMO 2003", ok, ""); close("p57 equality for AP", D.sum()**2, 2*(49-1)/3*(D**2).sum())
ident("p57 sum (2i-n-1)^2", sp.summation((2*sp.Symbol('i') - n_ - 1)**2, (sp.Symbol('i'), 1, n_)) - n_*(n_**2 - 1)/3)
ok = True
for trial in range(100000):
    n = int(rng.integers(3, 9)); tv = np.exp(rng.normal(size=n) * rng.uniform(0.01, 1))
    if tv.sum() * (1 / tv).sum() < n * n + 1:
        s3 = np.sort(tv)
        for i, j, l in itertools.combinations(range(n), 3):
            if s3[i] + s3[j] <= s3[l]: ok = False
true("p58 IMO 2004 implication", ok, "")
t1, t2, t3 = rng.uniform(0, 1, (3, N)) + 1e-9; t1 = t1 + t2 + t3 * 3
chk("p58 lemma (t1+t2+t3)(sum 1/t) >= 10 if t1 >= t2+t3", lambda a, b, c: (a + b + c) * (1/a + 1/b + 1/c) - 10, np.column_stack([t1, t2, t3]))
true("p58 (n-3+sqrt10)^2 >= n^2+1, n>=3", all((n - 3 + math.sqrt(10))**2 >= n*n + 1 - 1e-12 for n in range(3, 1000)), "")
close("p58 sharp n=3: (2,1,1)", (2+1+1)*(0.5+1+1), 10)
Q = pos(4); Q = -np.sort(-Q, 1); Q = Q / Q.sum(1, keepdims=True)
chk("p59 IMO 2020", lambda a,b,c,d: 1 - (a+2*b+3*c+4*d) * a**a * b**b * c**c * d**d, Q)
chk("p59 step (a+2b+3c+4d)(sum a^2) <= (sum a)^3", lambda a,b,c,d: (a+b+c+d)**3 - (a+2*b+3*c+4*d)*(a*a+b*b+c*c+d*d), Q)
ok = True
for trial in range(20000):
    m = int(rng.integers(1, 10)); xv = np.exp(rng.normal(size=m + 2))
    an = math.sqrt(xv[:m].sum() * (1 / xv[:m]).sum()); an2 = math.sqrt(xv.sum() * (1 / xv).sum())
    if not an2 > an + 2 - 1e-12: ok = False
true("p60 IMO 2023: a_{n+2} > a_n + 2", ok, ""); true("p60 1 + 3*1011 = 3034", 1 + 3 * 1011 == 3034 and 1 + 2 * 1011 == 2023)

true("c4-intcs e + 1/e > 3", e + 1/e > 3, f"{e+1/e:.4f}")
nK = sp.Symbol('n'); eK = nK*(nK-1)/2
ident("e4-12 equality for K_n", eK*(4*eK - nK**2)/(3*nK) - nK*(nK-1)*(nK-2)/6)
true("p48 example a_k=k+1 gives equality at n=1", 2 < (1+2)/1 <= 3)
true("p54 n=3 bound 3.8 > 3", 3 < 3*(1+math.sqrt(17))/4 < 3.9, f"{3*(1+math.sqrt(17))/4:.3f}")
true("p37 infinite sum ~2.612", abs(np.sum(k**-1.5) + 2/math.sqrt(1e6) - 2.612) < 1e-3)
true("p24 min ~0.028 at 4^(-1/3)", abs((4**(-1/3))**4 - 4**(-1/3) + 0.5 - 0.0275) < 1e-3)
# =============================== Revision pass: equality cases and new claims ===============================
close("imo73: root x=-1 at a=4/5,b=-2/5", 1 - 0.8 - 0.4 - 0.8 + 1, 0, 1e-12)
close("p01 equality a=b=1/2", (1 + 2) * (1 + 2), 9)
close("p05 equality a=b=c=1/3", 3 * math.sqrt(2 / 3), math.sqrt(6))
# p06 (new): min (x^2+3)/sqrt(x^2+2) = 3 sqrt2/2 at x = 0
chk("p06 (x^2+3)/sqrt(x^2+2) >= 3sqrt2/2", lambda x: (x*x + 3) / np.sqrt(x*x + 2) - 1.5 * math.sqrt(2), reals(1))
close("p06 value at x=0", 3 / math.sqrt(2), 1.5 * math.sqrt(2))
ident("p06 t + 1/t = (t^2+1)/t", t_ + 1/t_ - (t_**2 + 1)/t_)
tt = np.linspace(math.sqrt(2), 50, 200001)
true("p06 split: t/2 >= sqrt2/2 and t/2+1/t >= sqrt2 on t>=sqrt2", np.all(tt/2 + 1/tt >= math.sqrt(2) - 1e-12), "")
# p10 (new, IMO 2007): max|x_i-a_i| >= d/2 for non-decreasing x, with equality for x_i = prefix max - d/2
ok = True; okb = True
for trial in range(4000):
    n = int(rng.integers(1, 9)); av = rng.normal(size=n) * 3
    dv = max(max(av[:i+1]) - min(av[i:]) for i in range(n))
    xb = np.maximum.accumulate(av) - dv / 2
    if abs(np.abs(xb - av).max() - dv / 2) > 1e-12 or np.any(np.diff(xb) < -1e-12): okb = False
    for _ in range(20):
        xv = np.sort(av + rng.normal(size=n) * rng.uniform(0, 3))
        if np.abs(xv - av).max() < dv / 2 - 1e-12: ok = False
    if dv < 0: ok = False
true("p10 IMO 2007 (a) d >= 0 and max|x-a| >= d/2", ok, ""); true("p10 IMO 2007 (b) construction attains d/2", okb, "")
# p18 (new, USAMO 1977): (sum)(sum 1/) <= 25 + 6(sqrt(p/q)-sqrt(q/p))^2, equality 2+3 split
ok = True; okeq = True
for trial in range(3000):
    pp = math.exp(rng.uniform(-3, 3)); qq = pp * math.exp(rng.uniform(0, 4))
    bound = 25 + 6 * (math.sqrt(pp/qq) - math.sqrt(qq/pp))**2
    V = rng.uniform(pp, qq, (200, 5)); V[:50] = np.where(rng.uniform(size=(50, 5)) < 0.5, pp, qq)
    F = V.sum(1) * (1 / V).sum(1)
    if F.max() > bound * (1 + 1e-12): ok = False
    v23 = np.array([pp, pp, qq, qq, qq])
    if abs(v23.sum() * (1/v23).sum() - bound) > 1e-9 * bound: okeq = False
true("p18 USAMO 1977 bound", ok, ""); true("p18 equality at 2+3 split", okeq, "")
pS, qS, kS = sp.symbols('p q k', positive=True)
ident("p18 corner formula", (kS*pS + (5-kS)*qS) * (kS/pS + (5-kS)/qS) - 25 - kS*(5-kS)*(sp.sqrt(pS/qS) - sp.sqrt(qS/pS))**2)
true("p18 max k(5-k) = 6", max(k_ * (5 - k_) for k_ in range(6)) == 6, "")
# p45 (new, Sperner): brute force n <= 4, LYM on random antichains
for n in range(1, 5):
    subs = list(range(1 << n)); best = 0
    for fam in range(1, 1 << (1 << n)):
        mem = [S for S in subs if fam >> S & 1]
        if len(mem) <= best: continue
        if all(not (A != B and A & B == A) for A in mem for B in mem): best = len(mem)
    true(f"p45 Sperner n={n}: max antichain = C(n,n//2)", best == math.comb(n, n // 2), f"max {best}")
ok = True
for trial in range(300):
    n = int(rng.integers(2, 9)); fam = []
    for S in rng.permutation(1 << n):
        S = int(S)
        if all(not (S & A == S or S & A == A) for A in fam): fam.append(S)
    if sum(1 / math.comb(n, bin(A).count('1')) for A in fam) > 1 + 1e-12: ok = False
true("p45 LYM sum <= 1 on random antichains", ok, "")
true("p45 middle binomial is largest", all(math.comb(n, k_) <= math.comb(n, n // 2) for n in range(1, 60) for k_ in range(n + 1)), "")
# p19 (new, IMO 2006): M = 9 sqrt2/32
E06 = a_*b_*(a_**2 - b_**2) + b_*c_*(b_**2 - c_**2) + c_*a_*(c_**2 - a_**2)
ident("p19 factorisation", E06 - (a_ - b_)*(a_ - c_)*(b_ - c_)*(a_ + b_ + c_))
ident("p19 Q + s^2 = 3T", ((a_-b_)**2 + (b_-c_)**2 + (c_-a_)**2) + (a_+b_+c_)**2 - 3*(a_**2 + b_**2 + c_**2))
Rr = reals(3)
chk("p19 |E| <= 9sqrt2/32 T^2", lambda a, b, c: 9*math.sqrt(2)/32 - np.abs(a*b*(a*a-b*b) + b*c*(b*b-c*c) + c*a*(c*c-a*a)) / (a*a+b*b+c*c)**2, Rr)
r2 = 3 * sp.sqrt(2) / 2; tr = {a_: 1 - r2, b_: 1, c_: 1 + r2}
ident("p19 equality triple", sp.Abs(E06.subs(tr)) - 9*sp.sqrt(2)/32 * ((1-r2)**2 + 1 + (1+r2)**2)**2)
chk("p19 step (uv(u+v))^2 <= Q^3/54", lambda u, v: 1 - 54 * (u*v*(u+v))**2 / (u*u + v*v + (u+v)**2)**3, pos(2))
# p21 (new, USAMO 2017): min 2/3 at cyclic shifts of (2,2,0,0)
ident("p21 tangent bound", 1/(t_**3 + 4) - sp.Rational(1, 4) + t_/12 - t_*(t_ + 1)*(t_ - 2)**2 / (12*(t_**3 + 4)))
D4 = simplex(4) * 4; D4[:N//10, 2:] = 0; D4[:N//10] *= 4 / D4[:N//10].sum(1, keepdims=True)
f21 = lambda a, b, c, d: a/(b**3+4) + b/(c**3+4) + c/(d**3+4) + d/(a**3+4)
chk("p21 sum >= 2/3", lambda a, b, c, d: f21(a, b, c, d) - 2/3, D4)
for sh in range(4):
    v = np.roll([2.0, 2.0, 0.0, 0.0], sh); close(f"p21 equality shift {sh}", f21(*v), 2/3)
close("p21 (1,1,1,1) gives 4/5", f21(1, 1, 1, 1), 0.8)
# p22 (new, IMO 1997): some permutation has |sum k y_k| <= (n+1)/2
ok = True
for trial in range(3000):
    n = int(rng.integers(1, 8)); xv = rng.uniform(-(n+1)/2, (n+1)/2, n)
    xv[-1] = rng.choice([-1, 1]) - xv[:-1].sum()
    if abs(xv[-1]) > (n+1)/2: continue
    w = np.arange(1, n + 1)
    if min(abs(w @ np.array(pm)) for pm in itertools.permutations(xv)) > (n+1)/2 + 1e-12: ok = False
true("p22 IMO 1997 (exhaustive over permutations)", ok, "")
nS = sp.Symbol('n'); kS2 = sp.Symbol('k')
ident("p22 S(y)+S(reverse) weights", kS2 + (nS + 1 - kS2) - (nS + 1))
close("p07 equality a=b=c=1", 3 / 2, 1.5)
close("p09 equality a=b=c=1", 3, 3)
close("p17 equality x=y=z=3/2", math.sqrt(4.5), 3 * math.sqrt(0.5))
xe, ye, ze = -1, -2 - sp.sqrt(5), sp.sqrt(5) - 2
ident("p20 equality example xyz=1", xe * ye * ze - 1)
ident("p20 equality example sum = 1", sum(t**2 / (t - 1)**2 for t in (xe, ye, ze)) - 1)
ident("p20 equality example a+b+c=1", sum(t / (t - 1) for t in (xe, ye, ze)) - 1)
# p46: AM-GM step a/b + a/b + b/c >= 3a/cbrt(abc)
chk("p46 AM-GM step", lambda a, b, c: 2*a/b + b/c - 3*a/np.cbrt(a*b*c), P3)
q1 = a_*a_ - 2*a_*b_ + b_*c_ - c_*c_ + c_*a_
q2 = q1.subs({a_: b_, b_: c_, c_: a_}, simultaneous=True); q3 = q2.subs({a_: b_, b_: c_, c_: a_}, simultaneous=True)
ident("p52 q1+q2+q3 = 0", q1 + q2 + q3)
bb = (a_**2 + a_ - 1) / (2*a_ - 1)
ident("p52 q1 = 0 at b(a), c=1", q1.subs({b_: bb, c_: 1}))
ident("p52 q2 at b(a), c=1", q2.subs({b_: bb, c_: 1}) + (a_ - 1)*(a_**3 - 6*a_**2 + 5*a_ - 1) / (2*a_ - 1)**2)
true("p52 c=0 forces a=b=0", sp.solve([q1.subs(c_, 0), q2.subs(c_, 0)], [a_, b_], dict=True) == [{a_: 0, b_: 0}], "")
u_ = sp.Symbol('u'); cub = 8*u_**3 + 4*u_**2 - 4*u_ - 1
true("p52 cos(2pi/7) root of 8u^3+4u^2-4u-1", sp.minimal_polynomial(sp.cos(2*sp.pi/7), u_) == cub, "")
trp = {a_: (1 - 4*u_**3 + 3*u_) / 2, b_: 1 - u_**2, c_: (1 - u_) / 2}
true("p52 sin^2 triple kills q1,q2 exactly", all(sp.rem(sp.expand(q.subs(trp, simultaneous=True)), cub, u_) == 0 for q in (q1, q2)), "")
rts = sorted(np.roots([1, -6, 5, -1]).real)
true("p52 cubic roots real ~0.308,0.643,5.049", np.allclose(rts, [0.308, 0.643, 5.049], atol=1e-3), str(np.round(rts, 4)))
sv2 = [math.sin(kk*pi/7)**2 for kk in (4, 2, 1)]
true("p52 shifts of triple give the cubic roots", np.allclose(sorted([sv2[0]/sv2[2], sv2[1]/sv2[0], sv2[2]/sv2[1]]), rts), "")
def carl_ratio(n):
    kk = np.arange(1, n + 1); G = np.exp(-np.cumsum(np.log(kk)) / kk); return G.sum() / (1 / kk).sum()
close("p53 ratio a_k=1/k, n=100 ~ 1.94", carl_ratio(100), 1.94, 3e-3)
close("p53 ratio a_k=1/k, n=10^6 ~ 2.43", carl_ratio(10**6), 2.43, 3e-3)
true("p53 ratio increasing towards e", carl_ratio(10**4) < carl_ratio(10**6) < e, "")

finish()
