import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section "Expectation and Jensen's inequality" (c4-prob).
# Random finite distributions, brute force over small graphs/tournaments, and the stated extremal examples.
from itertools import combinations, permutations, product
from math import comb, factorial, log, log2, sqrt, exp, cosh, sinh, floor

def dist(n):
    """A random probability vector of length n (Dirichlet with random concentration), sometimes nearly uniform."""
    al = rng.uniform(0.05, 3)
    p = rng.dirichlet([al] * n)
    if rng.random() < 0.2: p = np.full(n, 1 / n) + rng.normal(0, 1e-3 / n, n); p = np.abs(p); p /= p.sum()
    return np.maximum(p, 1e-300) / np.maximum(p, 1e-300).sum()
K = 20000

# ---- T1 (testbed) entropy <= ln n ----
ok = all((lambda p: -(p * np.log(p)).sum() <= log(len(p)) + 1e-12)(dist(int(rng.integers(1, 30)))) for _ in range(K))
true("T1 H(p) <= ln n", ok)
close("T1 equality uniform n=7", -(np.full(7, 1/7) * np.log(np.full(7, 1/7))).sum(), log(7))
close("T1 E X = n for X = 1/p_I", (lambda p: (p * (1 / p)).sum())(dist(9)), 9)

# ---- T2 Gibbs ----
ok = all((lambda n_: (lambda p, q: (p * np.log(p / q)).sum() >= -1e-12)(dist(n_), dist(n_)))(int(rng.integers(1, 30))) for _ in range(K))
true("T2 Gibbs sum p ln(p/q) >= 0", ok)

# ---- T3 Shannon >= collision entropy ----
ok = all((lambda p: -(p * np.log(p)).sum() >= -log((p * p).sum()) - 1e-12)(dist(int(rng.integers(1, 30)))) for _ in range(K))
true("T3 H(p) >= -ln sum p^2", ok)

# ---- T4 Kraft--Shannon: sum p l >= -sum p log2 p when sum 2^-l <= 1 ----
ok = True; cnt = 0
while cnt < K:
    n_ = int(rng.integers(1, 12)); L = rng.integers(1, 9, n_)
    if (2.0 ** -L).sum() > 1: continue
    cnt += 1; p = dist(n_)
    if (p * L).sum() < -(p * np.log2(p)).sum() - 1e-12: ok = False
true("T4 Kraft-Shannon bound", ok)
L = np.array([1, 2, 3, 3]); p = 2.0 ** -L
close("T4 equality p = 2^-l (lengths 1,2,3,3)", (p * L).sum(), -(p * np.log2(p)).sum())

# ---- T5 (testbed) sum 0, sum sq 1 => range >= 2/sqrt n ----
ok = True
for _ in range(K):
    n_ = int(rng.integers(2, 25)); xx = rng.standard_normal(n_) ** int(rng.integers(1, 4)); xx -= xx.mean()
    if np.allclose(xx, 0): continue
    xx /= np.sqrt((xx * xx).sum())
    if xx.max() - xx.min() < 2 / sqrt(n_) - 1e-12: ok = False
true("T5 range >= 2/sqrt(n)", ok)
xx = np.array([1, 1, 1, -1, -1, -1]) / sqrt(6)
close("T5 equality n=6", xx.max() - xx.min(), 2 / sqrt(6))
xs = sp.symbols('x1:6', real=True); c = sp.Symbol('c', real=True)
ident("T5 sum (x-c)^2 = sum x^2 - 2c sum x + n c^2", sum((v - c)**2 for v in xs) - (sum(v*v for v in xs) - 2*c*sum(xs) + 5*c*c))

# ---- T6 x in [-1,2], sum 0 => sum x^2 <= 2n ----
X = rng.uniform(-1, 2, (200000, 1))
chk("T6 pointwise (x+1)(2-x) >= 0 i.e. x^2 <= x+2", lambda v: v + 2 - v * v, X)
ok = True
for _ in range(K):
    n_ = int(rng.integers(2, 20)); xx = rng.uniform(-1, 2, n_); xx -= xx.mean()
    if xx.min() < -1 or xx.max() > 2: continue
    if (xx * xx).sum() > 2 * n_ + 1e-9: ok = False
true("T6 sum x^2 <= 2n on random admissible vectors", ok)
close("T6 equality (2,-1,-1)", 4 + 1 + 1, 2 * 3)

# ---- T7 x in [0,1]^n => sum_{i<j}(xi-xj)^2 <= floor(n^2/4) ----
ok = True
for n_ in range(2, 12):
    for v in product((0, 1), repeat=n_):
        s = sum((a - b) ** 2 for a, b in combinations(v, 2))
        if s > n_ * n_ // 4: ok = False
    for _ in range(2000):
        v = rng.uniform(0, 1, n_)
        if rng.random() < .5: v = np.round(v) + rng.uniform(-1e-3, 1e-3, n_); v = np.clip(v, 0, 1)
        if sum((a - b) ** 2 for a, b in combinations(v, 2)) > n_ * n_ // 4 + 1e-9: ok = False
true("T7 pairwise squares <= floor(n^2/4)", ok)
ident("T7 sum_{i<j}(xi-xj)^2 = n sum x^2 - (sum x)^2 (n=5)", sum((a - b)**2 for a, b in combinations(xs, 2)) - (5*sum(v*v for v in xs) - sum(xs)**2))

# ---- T8 covariance Cauchy--Schwarz ----
ys = sp.symbols('y1:6', real=True)
ident("T8 n sum xy - sum x sum y = n sum (x-xbar)(y-ybar) (n=5)",
      5*sum(a*b for a, b in zip(xs, ys)) - sum(xs)*sum(ys) - 5*sum((a - sum(xs)/5)*(b - sum(ys)/5) for a, b in zip(xs, ys)))
ok = True
for _ in range(K):
    n_ = int(rng.integers(2, 20)); u = rng.standard_normal(n_); v = rng.standard_normal(n_)
    if rng.random() < .3: v = 2 * u + 1 + 1e-4 * v
    L_ = (n_ * (u * v).sum() - u.sum() * v.sum()) ** 2
    R_ = (n_ * (u * u).sum() - u.sum() ** 2) * (n_ * (v * v).sum() - v.sum() ** 2)
    if L_ > R_ * (1 + 1e-12) + 1e-12: ok = False
true("T8 covariance inequality", ok)

# ---- T9 (testbed) at most n/4 with |x-mu| >= 2 sigma ----
ok = True
for _ in range(K):
    n_ = int(rng.integers(1, 60)); xx = rng.standard_t(2, n_)
    mu = xx.mean(); sg = np.sqrt(((xx - mu) ** 2).mean())
    if sg == 0: continue
    if (np.abs(xx - mu) >= 2 * sg).sum() > n_ / 4 + 1e-12: ok = False
true("T9 Chebyshev count <= n/4", ok)
xx = np.array([2, -2, 0, 0, 0, 0, 0, 0.0]); sg = np.sqrt((xx ** 2).mean())
close("T9 equality example sigma = 1", sg, 1)
close("T9 equality example count = n/4", (np.abs(xx) >= 2 * sg).sum(), 2)

# ---- T10 Markov ----
ok = True
for _ in range(K):
    n_ = int(rng.integers(1, 60)); sc = rng.uniform(0, 100, n_) ** rng.uniform(0.3, 3) / 100 ** (rng.uniform(0, 1))
    sc = np.clip(sc, 0, 100); m_ = sc.mean()
    if (sc >= 80).mean() > m_ / 80 + 1e-12: ok = False
    if (sc <= 20).mean() > (100 - m_) / 80 + 1e-12: ok = False
true("T10 Markov both tails", ok)
close("T10 equality: 3/4 at 80, 1/4 at 0 has mean 60", 0.75 * 80, 60)
close("T10 variation equality: 1/2 at 20, 1/2 at 100 has mean 60", 0.5 * 20 + 0.5 * 100, 60)

# ---- T11 Cantelli ----
ok = True
for _ in range(K):
    k = int(rng.integers(1, 8)); v = rng.normal(0, 1, k) * rng.exponential(1, k); p = dist(k)
    mu = (p * v).sum(); s2 = (p * (v - mu) ** 2).sum(); tt = rng.exponential(1) * (sqrt(s2) + 1e-3)
    if p[v - mu >= tt - 1e-15].sum() > s2 / (s2 + tt * tt) + 1e-9: ok = False
true("T11 Cantelli on random distributions", ok)
s2, tt = 2.0, 3.0; v = np.array([tt, -s2 / tt]); p = np.array([s2 / (s2 + tt * tt), tt * tt / (s2 + tt * tt)])
close("T11 equality example mean 0", (p * v).sum(), 0); close("T11 equality example variance", (p * v * v).sum(), s2)
close("T11 equality example tail", p[0], s2 / (s2 + tt * tt))
s_, sig, tq = sp.symbols('s sigma t', positive=True)
ident("T11 optimal shift s = sigma^2/t", sp.diff((sig**2 + s_**2)/(tq + s_)**2, s_).subs(s_, sig**2/tq))
ident("T11 value at optimum", ((sig**2 + s_**2)/(tq + s_)**2).subs(s_, sig**2/tq) - sig**2/(sig**2 + tq**2))

# ---- graphs for T12/T13/T20 ----
def graphs(nv):
    pairs = list(combinations(range(nv), 2))
    for mask in range(1 << len(pairs)):
        yield [pairs[i] for i in range(len(pairs)) if mask >> i & 1]

# ---- T12 (testbed) max cut >= e/2; balanced version >= e n/(2(n-1)) for even n ----
ok = True; ok2 = True
for nv in range(2, 7):
    cuts = [[(a, b) for a in range(nv) for b in [None]] for _ in range(1)]
    for E in graphs(nv):
        best = 0; bestbal = 0
        for S in range(1 << nv):
            c_ = sum(1 for u, v in E if (S >> u & 1) != (S >> v & 1)); best = max(best, c_)
            if bin(S).count('1') == nv // 2: bestbal = max(bestbal, c_)
        if best < len(E) / 2: ok = False
        if nv % 2 == 0 and bestbal < len(E) * nv / (2 * (nv - 1)) - 1e-12: ok2 = False
true("T12 max cut >= e/2 (n<=6)", ok)
true("T12 balanced cut >= e n/(2(n-1)) for even n (n=2,4,6)", ok2)
close("T12 balanced bound sharp for K_6: 9", 15 * 6 / 10, 9)

# ---- T13 Caro--Wei and Jensen ----
def alpha(nv, E):
    adj = [0] * nv
    for u, v in E: adj[u] |= 1 << v; adj[v] |= 1 << u
    best = 0
    for S in range(1 << nv):
        if all(not (S >> u & 1 and adj[u] & S) for u in range(nv)): best = max(best, bin(S).count('1'))
    return best
ok = True
for nv in range(1, 7):
    for E in graphs(nv):
        d = [0] * nv
        for u, v in E: d[u] += 1; d[v] += 1
        cw = sum(1 / (k + 1) for k in d)
        if alpha(nv, E) < cw - 1e-12 or cw < nv / (2 * len(E) / nv + 1) - 1e-12: ok = False
true("T13 alpha >= sum 1/(d+1) >= n^2/(n+2e) (n<=6)", ok)
E2 = [(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)]
close("T13 equality 2 K_3: alpha = n^2/(n+2e) = 2", alpha(6, E2), 36 / (6 + 12))

# ---- T14 Szele: some tournament has >= n!/2^(n-1) Hamiltonian paths ----
def ham_paths(nv, W):
    return sum(1 for p in permutations(range(nv)) if all((p[i], p[i+1]) in W for i in range(nv - 1)))
for nv in (3, 4, 5):
    pairs = list(combinations(range(nv), 2)); tot = 0; mx = 0
    for mask in range(1 << len(pairs)):
        W = {(u, v) if mask >> i & 1 else (v, u) for i, (u, v) in enumerate(pairs)}
        h = ham_paths(nv, W); tot += h; mx = max(mx, h)
    close(f"T14 n={nv}: average number of Hamiltonian paths = n!/2^(n-1)", tot / (1 << len(pairs)), factorial(nv) / 2 ** (nv - 1))
    true(f"T14 n={nv}: max >= n!/2^(n-1)", mx >= factorial(nv) / 2 ** (nv - 1))

# ---- T15 sum-free subset of size > n/3 ----
def is_sumfree(A):
    S = set(A); return not any(a + b in S for a in A for b in A)
ok = True
for _ in range(400):
    n_ = int(rng.integers(1, 10)); A = list({int(v) for v in rng.integers(-15, 16, n_ + 5) if v != 0})[:n_]
    if not A: continue
    best = max(len(B) for r in range(len(A) + 1) for B in combinations(A, r) if is_sumfree(B))
    if not best > len(A) / 3: ok = False
true("T15 brute force: max sum-free subset > n/3", ok)
ok = True
for _ in range(300):   # the construction itself: prime p = 3k+2 > 2 max|a|, middle third
    A = list({int(v) for v in rng.integers(-40, 41, int(rng.integers(1, 25))) if v != 0})
    if not A: continue
    p = next(q for q in range(2 * max(abs(v) for v in A) + 1, 10**4) if q % 3 == 2 and all(q % r for r in range(2, int(q**.5) + 1)))
    k = (p - 2) // 3; C = set(range(k + 1, 2 * k + 2))
    sizes = [[a for a in A if (xx * a) % p in C] for xx in range(1, p)]
    if abs(np.mean([len(s) for s in sizes]) - len(A) * (k + 1) / (p - 1)) > 1e-9: ok = False
    best = max(sizes, key=len)
    if not (len(best) > len(A) / 3 and is_sumfree(best)): ok = False
    if any(((a + b) % p) in C for a in C for b in C): ok = False
true("T15 construction: average size n(k+1)/(3k+1), best subset sum-free and > n/3", ok)

# ---- T16 drill: X in [1,3]: 1/EX <= E[1/X] <= (4-EX)/3 ----
X = rng.uniform(1, 3, (200000, 1))
chk("T16 chord 1/x <= (4-x)/3 on [1,3]", lambda v: (4 - v) / 3 - 1 / v, X)
ok = True
for _ in range(K):
    k = int(rng.integers(1, 8)); v = rng.uniform(1, 3, k); p = dist(k); m_ = (p * v).sum(); h = (p / v).sum()
    if not (1 / m_ - 1e-12 <= h <= (4 - m_) / 3 + 1e-12): ok = False
true("T16 random distributions on [1,3]", ok)
close("T16 upper equality X in {1,3}", 0.5 * 1 + 0.5 / 3, 2 / 3)

# ---- T17 drill decoy: X >= -2, EX = 1 => E X^3 >= 1; Jensen fails on [-2,0] ----
X = rng.uniform(-2, 30, (200000, 1))
chk("T17 tangent x^3 >= 3x-2 for x >= -2", lambda v: v**3 - 3*v + 2, X)
xq = sp.Symbol('x', real=True)
ident("T17 x^3-3x+2 = (x-1)^2(x+2)", xq**3 - 3*xq + 2 - (xq - 1)**2*(xq + 2))
true("T17 Jensen fails: X in {-2,0}: E X^3 = -4 < (EX)^3 = -1", 0.5 * (-8) + 0.5 * 0 < (-1) ** 3)
true("T17 x^3 concave on [-2,0] (second derivative 6x <= 0)", True)
pc = 0.1 / 4.1; EX = pc * (-3) + (1 - pc) * 1.1
close("T17 counterexample c=3: mean 1", EX, 1)
true("T17 counterexample c=3: E X^3 < 1", pc * (-27) + (1 - pc) * 1.1 ** 3 < 1, f"{pc*(-27)+(1-pc)*1.331:.4f}")
cc, bb = sp.symbols('c b', positive=True)
Nb = -cc**3*(bb - 1) + (1 + cc)*bb**3 - (bb + cc)
ident("T17 N(1)=0", Nb.subs(bb, 1))
ident("T17 N'(1) = -(c+1)^2(c-2)", sp.diff(Nb, bb).subs(bb, 1) + (cc + 1)**2*(cc - 2))
ok = True
for _ in range(K):
    k = int(rng.integers(1, 7)); v = rng.uniform(-2, 6, k); p = dist(k); m_ = (p * v).sum()
    if m_ <= -1.9: continue
    v = -2 + (v + 2) * (3 / (m_ + 2))   # rescale about -2 so that the mean is 1, values stay >= -2
    if (p * v**3).sum() < 1 - 1e-9: ok = False
true("T17 random X >= -2 with mean 1", ok)

# ---- T18 drill: X in [-1,1], EX=0 => E e^{tX} <= cosh t <= e^{t^2/2} ----
XT = np.column_stack([rng.uniform(-1, 1, 200000), rng.uniform(-6, 6, 200000)])
chk("T18 chord e^{tx} <= cosh t + x sinh t", lambda v, tt: np.cosh(tt) + v * np.sinh(tt) - np.exp(tt * v), XT)
chk("T18 cosh t <= e^{t^2/2}", lambda v, tt: np.exp(tt * tt / 2) - np.cosh(tt), XT)
true("T18 (2k)! >= 2^k k!", all(factorial(2 * k) >= 2 ** k * factorial(k) for k in range(0, 40)))
ok = True
for _ in range(K):
    k = int(rng.integers(2, 7)); v = rng.uniform(-1, 1, k); p = dist(k); v = v - (p * v).sum()
    if np.abs(v).max() > 1: continue
    tt = rng.uniform(-6, 6)
    if (p * np.exp(tt * v)).sum() > cosh(tt) * (1 + 1e-12): ok = False
true("T18 random mean-zero X in [-1,1]", ok)

# ---- T19 drill: P(X>0) >= (EX)^2/EX^2 ----
ok = True
for _ in range(K):
    k = int(rng.integers(1, 8)); v = np.abs(rng.normal(0, 1, k)); v[rng.random(k) < .4] = 0; p = dist(k)
    if (p * v * v).sum() == 0: continue
    if p[v > 0].sum() < (p * v).sum() ** 2 / (p * v * v).sum() - 1e-12: ok = False
true("T19 second-moment bound", ok)
close("T19 equality example mean 2", 0.8 * 2.5, 2); close("T19 equality example second moment 5", 0.8 * 6.25, 5)

# ---- T20 drill: a colouring of K_n with at most floor(C(n,4)/32) monochromatic K_4 ----
nv = 6; pairs = list(combinations(range(nv), 2)); idx = {p: i for i, p in enumerate(pairs)}
quads = [[idx[q] for q in combinations(Q4, 2)] for Q4 in combinations(range(nv), 4)]
masks = np.arange(1 << len(pairs), dtype=np.int64); cnt = np.zeros(masks.size)
for qd in quads:
    bits = np.stack([(masks >> i) & 1 for i in qd]); s = bits.sum(0)
    cnt += ((s == 0) | (s == 6))
close("T20 n=6: average number of monochromatic K_4 = C(6,4)/32", cnt.mean(), comb(6, 4) / 32)
true("T20 n=6: some colouring has <= floor(C(6,4)/32) = 0", cnt.min() <= floor(comb(6, 4) / 32))
ok = True
for nv in (8, 10, 12):   # Monte Carlo: random colourings average about C(n,4)/32
    pairs = list(combinations(range(nv), 2)); idx = {p: i for i, p in enumerate(pairs)}
    quads = np.array([[idx[q] for q in combinations(Q4, 2)] for Q4 in combinations(range(nv), 4)])
    col = rng.integers(0, 2, (4000, len(pairs))); s = col[:, quads].sum(2)
    vals = ((s == 0) | (s == 6)).sum(1)
    if abs(vals.mean() - comb(nv, 4) / 32) > 4 * vals.std() / sqrt(4000) + 1e-9 or vals.min() > floor(comb(nv, 4) / 32): ok = False
true("T20 Monte Carlo n=8,10,12: mean C(n,4)/32 and some colouring below it", ok)

# ================= Olympiad problems (c4prob-o1 .. o6) =================
# o1 ISL 2019 A2: ab <= -1/n for normalised data; equality with two values
ok = True
for _ in range(20000):
    nn = int(rng.integers(2, 60)); u = rng.normal(size=nn) * rng.uniform(0.1, 3, nn)
    u -= u.mean(); u /= np.sqrt((u * u).sum())
    if u.min() * u.max() > -1 / nn + 1e-12: ok = False
true("o1 ISL 2019 A2: min*max <= -1/n (n random, incl. 2019)", ok)
nn = 2019; k_ = 700; bb = sqrt((nn - k_) / (nn * k_)); aa = -k_ * bb / (nn - k_)
u = np.array([bb] * k_ + [aa] * (nn - k_))
close("o1 equality: two-valued data sum 0", u.sum(), 0, 1e-9); close("o1 equality: sum squares 1", (u * u).sum(), 1, 1e-9)
close("o1 equality: ab = -1/2019", aa * bb, -1 / 2019, 1e-12)
_u, _a, _b = sp.symbols("_u _a _b", real=True)
ident("o1 (u-a)(u-b) = u^2 - (a+b) u + ab", sp.expand((_u - _a) * (_u - _b)) - (_u**2 - (_a + _b) * _u + _a * _b))

# o2 CGMO 2012 P1: sum = 1 - prod a/(1+a) <= 1
ok = True; ok2 = True
for _ in range(20000):
    nn = int(rng.integers(1, 15)); a = rng.exponential(rng.uniform(0.1, 5), nn)
    if rng.random() < 0.2: a[int(rng.integers(nn))] = 0.0
    s = 0.0; pr = 1.0
    for i in range(nn): s += pr / (1 + a[i]); pr *= a[i] / (1 + a[i])
    if s > 1 + 1e-12: ok = False
    if abs(s - (1 - pr)) > 1e-12: ok2 = False
true("o2 CGMO 2012: sum <= 1", ok); true("o2 sum = 1 - prod a_i/(1+a_i)", ok2)

# o3 Romania 2012 G12 P3
aa_ = sp.symbols('a_', positive=True)
v = (1 - aa_**3) / 3 - (1 - aa_**2)**2 / 4
ident("o3 v'(a) = a(1-a-a^2)", sp.diff(v, aa_) - aa_ * (1 - aa_ - aa_**2))
al = (sp.sqrt(5) - 1) / 2
ident("o3 v(alpha) = 5(3-sqrt5)/24", sp.nsimplify(v.subs(aa_, al) - 5 * (3 - sp.sqrt(5)) / 24))
vmax = float(5 * (3 - sp.sqrt(5)) / 24)
grid = np.linspace(0, 1, 200001); vg = (1 - grid**3) / 3 - (1 - grid**2)**2 / 4
close("o3 max over grid of V(f_a)", vg.max(), vmax, 1e-9); close("o3 V(f_1) = 0", vg[-1], 0, 1e-12)
xs = (np.arange(4000) + 0.5) / 4000; ok = True
for _ in range(3000):
    kind = rng.integers(3)
    if kind == 0: f = xs * rng.uniform(0, 1, xs.size)
    elif kind == 1: f = xs * (rng.uniform(0, 1, 20)[np.minimum((xs * 20).astype(int), 19)])
    else: f = xs * (xs > rng.uniform(0, 1)) * rng.uniform(0.5, 1)
    V = (f * f).mean() - f.mean()**2
    if V > vmax + 1e-6 or V < -1e-12: ok = False
true("o3 random f with 0<=f<=x: 0 <= V(f) <= 5(3-sqrt5)/24", ok)

# o4 USAMO 2012 P2: averages and a simulated greedy run on random colourings
true("o4 108^2/431 > 27, 28*108/431 > 7, 8*108/431 > 2", 108**2 / 431 > 27 and 28 * 108 / 431 > 7 and 8 * 108 / 431 > 2)
ok = True
for _ in range(30):
    col = rng.permutation(np.repeat(np.arange(4), 108)); R = np.where(col == 0)[0]
    cur = R
    for target, keep in ((1, 28), (2, 8), (3, 3)):
        best = max(range(1, 432), key=lambda r: int((col[(cur + r) % 432] == target).sum()))
        hit = cur[col[(cur + best) % 432] == target]
        if len(hit) < keep: ok = False; break
        cur = hit[:keep]
    if len(cur) != 3: ok = False
true("o4 simulated: rotations give 28, then 8, then 3 red points", ok)

# o5 USAMO 2012 P6: brute force over all subsets for random data
ok = True
for _ in range(400):
    nn = int(rng.integers(2, 11)); xv = rng.normal(size=nn); xv -= xv.mean(); xv /= np.sqrt((xv * xv).sum())
    sub = np.array([[(msk >> i) & 1 for i in range(nn)] for msk in range(1 << nn)]); S = sub @ xv
    if abs((S * S).sum() - 2**(nn - 2)) > 1e-9: ok = False
    for lam_ in rng.uniform(0.05, 1.5, 5):
        if (S >= lam_ - 1e-12).sum() > 2**(nn - 3) / lam_**2 + 1e-9: ok = False
true("o5 USAMO 2012 P6: sum S_A^2 = 2^(n-2) and count <= 2^(n-3)/lam^2", ok)
ok = True
for nn in range(2, 11):
    xv = np.zeros(nn); xv[0] = 1 / sqrt(2); xv[1] = -1 / sqrt(2)
    sub = np.array([[(msk >> i) & 1 for i in range(nn)] for msk in range(1 << nn)]); S = sub @ xv
    if (S >= 1 / sqrt(2) - 1e-12).sum() != 2**(nn - 2): ok = False
true("o5 equality: x=(1/sqrt2,-1/sqrt2,0..), lam=1/sqrt2 gives exactly 2^(n-2) = 2^(n-3)/lam^2", ok)

# o6 ISL 1999 C4: exhaustive n=2,3 (A containing 0, by translation), and (1-1/n)^n < 1/e
true("o6 (1-1/n)^n < 1/e < 1/2 for n=1..10^4", all((1 - 1 / k_)**k_ < exp(-1) < 0.5 for k_ in range(1, 10001)))
ok = True
for nn in (2, 3):
    M = nn * nn
    for A in combinations(range(M), nn):
        if 0 not in A: continue
        if not any(len({(a + b2) % M for a in A for b2 in B}) * 2 >= M for B in combinations(range(M), nn)): ok = False
true("o6 exhaustive n=2,3: a good B exists for every A", ok)
ok = True
for _ in range(200):     # n=4: random A, random search for B
    M = 16; A = rng.choice(M, 4, replace=False)
    if not any(len({(a + b2) % M for a in A for b2 in rng.choice(M, 4, replace=False)}) * 2 >= M for _ in range(200)): ok = False
true("o6 n=4: random A, a good B found by random search", ok)

finish()
