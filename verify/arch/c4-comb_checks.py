import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section "Inequalities in combinatorics" (c4-comb): brute force on small cases plus the algebra.
from itertools import combinations, permutations, product
from math import comb, factorial, floor, ceil, sqrt

x, n, t, e, m, b, lam = sp.symbols('x n t e m b lam', real=True)

def graphs(nv):
    """All graphs on nv vertices as (edge list, adjacency sets)."""
    pairs = list(combinations(range(nv), 2))
    for mask in range(1 << len(pairs)):
        E = [pairs[i] for i in range(len(pairs)) if mask >> i & 1]
        adj = [set() for _ in range(nv)]
        for u, v in E: adj[u].add(v); adj[v].add(u)
        yield E, adj

# ---- T01 (testbed): every edge in at most t triangles => e <= n(n+t)/4 ----
ok = True
for nv in range(2, 7):
    for E, adj in graphs(nv):
        if not E: continue
        tmax = max(len(adj[u] & adj[v]) for u, v in E)
        if len(E) > nv * (nv + tmax) / 4 + 1e-9: ok = False
        for u, v in E:   # the local step d(u)+d(v) <= n + (common neighbours)
            if len(adj[u]) + len(adj[v]) > nv + len(adj[u] & adj[v]): ok = False
true("T01 e<=n(n+t)/4, all graphs n<=6", ok)
true("T01 sum over edges of d(u)+d(v) = sum d^2 (all graphs n<=5)",
     all(sum(len(adj[u]) + len(adj[v]) for u, v in E) == sum(len(a)**2 for a in adj) for nv in range(1, 6) for E, adj in graphs(nv)))
# equality: balanced complete multipartite K_{r x s}
for r, s in [(2, 3), (3, 2), (3, 3), (4, 2)]:
    nv = r * s; d = nv - s; tt = nv - 2 * s; ee = nv * d // 2
    close(f"T01 equality K_{{{r}x{s}}}", ee, nv * (nv + tt) / 4)
ident("T01 CS step 4e^2/n <= (n+t)e  <=>  e <= n(n+t)/4", sp.expand((n*(n+t)/4 - e)*4*e/n - ((n+t)*e - 4*e**2/n)))

# ---- T02 friendship paradox: sum d^2/(2e) >= 2e/n ----
ok = True
for nv in range(2, 7):
    for E, adj in graphs(nv):
        if not E: continue
        d = [len(a) for a in adj]
        listed = [d[u] for v in range(nv) for u in adj[v]]
        if sum(listed) / len(listed) < 2 * len(E) / nv - 1e-12: ok = False
        if abs(sum(listed) / len(listed) - 2 * len(E) / nv) < 1e-12 and len(set(d)) != 1: ok = False
true("T02 friends' average degree >= average, eq iff regular", ok)

# ---- T03 marked cells: N <= (s+2)mn/(m+n) ----
ok = True
for (R, C) in [(2, 3), (3, 3), (3, 4), (2, 5)]:
    cells = list(product(range(R), range(C)))
    for mask in range(1, 1 << len(cells)):
        M = [cells[i] for i in range(len(cells)) if mask >> i & 1]
        r = [sum(1 for (i, j) in M if i == a) for a in range(R)]
        c = [sum(1 for (i, j) in M if j == a) for a in range(C)]
        s = max(r[i] + c[j] - 2 for (i, j) in M)
        if len(M) > (s + 2) * R * C / (R + C) + 1e-9: ok = False
true("T03 marked cells bound, boards up to 3x4", ok)
close("T03 equality: k per row/col on n x n, s=2k-2 (n=5,k=2)", 5 * 2, (2 * 2) * 25 / 10)

# ---- T04 (IMO 1998): C(x,2)+C(b-x,2) >= (b-1)^2/4 for odd b, integer x; brute force small a,b ----
ok = all(comb(xx, 2) + comb(bb - xx, 2) >= (bb - 1) ** 2 / 4 for bb in range(3, 40, 2) for xx in range(bb + 1))
true("T04 per-contestant agreeing pairs >= (b-1)^2/4", ok)
close("T04 minimum at x=(b-1)/2, b=9", comb(4, 2) + comb(5, 2), 64 / 4)
close("T04 real Jensen gives b(b-2)/4 only (b=9)", 2 * 4.5 * 3.5 / 2, 9 * 7 / 4)
ok = True
for a_, b_ in [(1, 3), (2, 3), (3, 3), (4, 3), (1, 5), (2, 5), (3, 5)]:
    best = None
    for R in product(range(1 << a_), repeat=b_):     # judge j's ratings as a bitmask over contestants
        k = max(a_ - bin(R[i] ^ R[j]).count('1') for i, j in combinations(range(b_), 2))
        best = k if best is None else min(best, k)
    if best / a_ < (b_ - 1) / (2 * b_) - 1e-12: ok = False
true("T04 brute force min k/a >= (b-1)/(2b)", ok)
ident("T04 algebra a(b-1)^2/4 <= k b(b-1)/2 <=> k/a >= (b-1)/(2b)", sp.simplify((b-1)**2/4 / (b*(b-1)/2) - (b-1)/(2*b)))

# ---- T05 some pair has >= 2e(2e-n)/(n^2(n-1)) common neighbours ----
ok = True
for nv in range(2, 7):
    for E, adj in graphs(nv):
        ee = len(E)
        best = max(len(adj[u] & adj[v]) for u, v in combinations(range(nv), 2))
        if best < 2 * ee * (2 * ee - nv) / (nv ** 2 * (nv - 1)) - 1e-12: ok = False
true("T05 common neighbours bound, n<=6", ok)
ident("T05 Jensen value n*C(2e/n,2) = e(2e-n)/n", n*(2*e/n)*(2*e/n-1)/2 - e*(2*e-n)/n)
ident("T05 equality K_n: value n-2", (2*e*(2*e-n)/(n**2*(n-1))).subs(e, n*(n-1)/2) - (n-2))

# ---- T06 lambda common neighbours => e <= n/4 (1+sqrt(1+4 lam (n-1))) ----
ok = True
for nv in range(2, 7):
    for E, adj in graphs(nv):
        L = max(len(adj[u] & adj[v]) for u, v in combinations(range(nv), 2))
        if len(E) > nv / 4 * (1 + sqrt(1 + 4 * L * (nv - 1))) + 1e-9: ok = False
true("T06 lambda-bound, all graphs n<=6", ok)
ident("T06 equality for K_n (lam=n-2)", sp.expand((n/4*(1+(2*n-3))) - n*(n-1)/2))
ident("T06 1+4(n-2)(n-1) = (2n-3)^2", 1+4*(n-2)*(n-1) - (2*n-3)**2)

# ---- T07 Goodman: monochromatic triangles >= n(n-1)(n-5)/24; even n: n(n-2)(n-4)/24 ----
def min_mono(nv):
    pairs = list(combinations(range(nv), 2)); idx = {p: i for i, p in enumerate(pairs)}
    tris = [(idx[(a, b_)], idx[(a, c)], idx[(b_, c)]) for a, b_, c in combinations(range(nv), 3)]
    masks = np.arange(1 << len(pairs), dtype=np.int64)
    cnt = np.zeros(masks.size, dtype=np.int64)
    for i, j, k in tris:
        bi, bj, bk = (masks >> i) & 1, (masks >> j) & 1, (masks >> k) & 1
        cnt += ((bi == bj) & (bj == bk)).astype(np.int64)
    return cnt.min()
for nv in (5, 6, 7):
    mm = min_mono(nv)
    bound = nv * (nv - 1) * (nv - 5) / 24 if nv % 2 else nv * (nv - 2) * (nv - 4) / 24
    true(f"T07 Goodman n={nv}: min {mm} >= {bound}", mm >= bound - 1e-9)
true("T07 K_6 has at least 2 (min is exactly 2)", min_mono(6) == 2)
ident("T07 C(n,3) - n(n-1)^2/8 = n(n-1)(n-5)/24", n*(n-1)*(n-2)/6 - n*(n-1)**2/8 - n*(n-1)*(n-5)/24)
ident("T07 even: C(n,3) - n^2(n-2)/8 = n(n-2)(n-4)/24", n*(n-1)*(n-2)/6 - n**2*(n-2)/8 - n*(n-2)*(n-4)/24)
true("T07 r(n-1-r) <= n(n-2)/4 for even n, integer r", all(r*(nv-1-r) <= nv*(nv-2)/4 for nv in range(2, 40, 2) for r in range(nv)))

# ---- T08 (testbed): 1..10 on a circle, some three consecutive sum >= 18, and 18 is attained ----
best = 10**9; witness = None
for p in permutations(range(2, 11)):
    a = (1,) + p
    mx = max(a[i] + a[(i+1) % 10] + a[(i+2) % 10] for i in range(10))
    if mx < best: best, witness = mx, a
close("T08 min over arrangements of max triple", best, 18)
w = (1, 4, 9, 5, 3, 7, 8, 2, 6, 10)
close("T08 the printed arrangement has max triple 18", max(w[i] + w[(i+1) % 10] + w[(i+2) % 10] for i in range(10)), 18)
true("T08 printed arrangement is a permutation of 1..10", sorted(w) == list(range(1, 11)))
close("T08 naive average 3*55/10", 3 * 55 / 10, 16.5)

# T08 variations: 1..3k+1 windows of 3 => >= ceil(9(k+1)/2); 1..2k+1 windows of 2 => >= 2k+3
for k in (1, 2):
    N_ = 3 * k + 1
    mn = min(max(a[i] + a[(i+1) % N_] + a[(i+2) % N_] for i in range(N_)) for p in permutations(range(2, N_ + 1)) for a in [(1,) + p])
    true(f"T08 variation k={k}: windows of 3 >= ceil(9(k+1)/2)", mn >= ceil(9 * (k + 1) / 2))
for k in (1, 2, 3, 4):
    N_ = 2 * k + 1
    mn = min(max(a[i] + a[(i+1) % N_] for i in range(N_)) for p in permutations(range(2, N_ + 1)) for a in [(1,) + p])
    true(f"T08 variation k={k}: adjacent pairs >= 2k+3", mn >= 2 * k + 3)
ident("T08 total after removing 1: (3k+1)(3k+2)/2-1 = 9k(k+1)/2", (3*x+1)*(3*x+2)/2 - 1 - 9*x*(x+1)/2)

# ---- T09 Erdos-Szekeres ----
def longest(seq, inc=True):
    L = []
    for i in range(len(seq)):
        L.append(1 + max([L[j] for j in range(i) if (seq[j] < seq[i]) == inc] or [0]))
    return max(L)
true("T09 every permutation of 5 has a monotone 3-subsequence", all(max(longest(p), longest(p, False)) >= 3 for p in permutations(range(5))))
sample_ok = all(max(longest(p), longest(p, False)) >= 4 for p in (tuple(rng.permutation(10)) for _ in range(3000)))
true("T09 random permutations of 10 have monotone 4-subsequence", sample_ok)
ext = [3, 2, 1, 6, 5, 4, 9, 8, 7]
true("T09 extremal sequence of 9 has no monotone 4", max(longest(ext), longest(ext, False)) == 3)

# ---- T10 Dirichlet: some 1<=q<=N with ||q alpha|| <= 1/(N+1); sharp at alpha=1/(N+1) ----
ok = True
for _ in range(20000):
    al = rng.uniform(-10, 10); N_ = int(rng.integers(1, 40))
    q = np.arange(1, N_ + 1); d = np.abs(q * al - np.round(q * al))
    if d.min() > 1 / (N_ + 1) + 1e-12: ok = False
true("T10 Dirichlet, random alpha", ok)
for N_ in (1, 5, 17):
    q = np.arange(1, N_ + 1); al = 1 / (N_ + 1)
    close(f"T10 sharp at alpha=1/(N+1), N={N_}", np.abs(q * al - np.round(q * al)).min(), 1 / (N_ + 1))

# ---- T11 tangent pigeonhole: among 7 reals two with 0 <= (x-y)/(1+xy) < 1/sqrt3 ----
ok = True
for _ in range(20000):
    X = np.tan(rng.uniform(-np.pi/2, np.pi/2, 7)) if rng.random() < .5 else rng.normal(0, 5, 7)
    found = any(0 <= (u - v) / (1 + u * v) < 1 / sqrt(3) and 1 + u * v > 0 for u in X for v in X if u != v)
    if not found: ok = False
true("T11 seven reals, random", ok)

# ---- T12 (testbed) no 3-chain => sum 1/C(n,|A|) <= 2, |F| <= C(n,k)+C(n,k+1) ----
def max_no3chain(nv):
    S = range(1 << nv)
    chains = [(a, b_, c) for a in S for b_ in S for c in S if a != b_ and b_ != c and a & b_ == a and b_ & c == b_]
    best = 0; lym_ok = True
    for F in range(1 << (1 << nv)):
        if any(F >> a & 1 and F >> b_ & 1 and F >> c & 1 for a, b_, c in chains): continue
        mem = [A for A in S if F >> A & 1]
        if sum(1 / comb(nv, bin(A).count('1')) for A in mem) > 2 + 1e-12: lym_ok = False
        best = max(best, len(mem))
    return best, lym_ok
for nv in (2, 3, 4):
    bst, lo = max_no3chain(nv)
    two = sorted([comb(nv, k) for k in range(nv + 1)])[-2:]
    true(f"T12 n={nv}: LYM-type sum <= 2 on every no-3-chain family", lo)
    close(f"T12 n={nv}: max family = sum of two largest binomials", bst, sum(two))
    true(f"T12 n={nv}: <= 2 C(n, n//2)", bst <= 2 * comb(nv, nv // 2))

# ---- T13 divisors of 30030 ----
primes = [2, 3, 5, 7, 11, 13]
close("T13 30030 = 2*3*5*7*11*13", np.prod(primes), 30030)
D3 = [a * b_ * c for a, b_, c in combinations(primes, 3)]
true("T13 the 20 three-prime divisors form an antichain", len(D3) == 20 and all(u % v for u in D3 for v in D3 if u != v))
close("T13 C(6,3)", comb(6, 3), 20)

# ---- T14 Bollobas two families: m <= C(a+b,a) (max clique search on small ground sets) ----
def bollobas_max(X, a_, b_):
    cand = [(frozenset(A), frozenset(B)) for A in combinations(range(X), a_) for B in combinations([v for v in range(X) if v not in A], b_)]
    ok = lambda P, Q: bool(P[0] & Q[1]) and bool(Q[0] & P[1])
    best = 0
    def grow(chosen, rest):
        nonlocal best
        best = max(best, len(chosen))
        for i, P in enumerate(rest):
            if len(chosen) + len(rest) - i <= best: return
            grow(chosen + [P], [Q for Q in rest[i+1:] if ok(P, Q)])
    grow([], cand)
    return best
for (X, a_, b_) in [(3, 1, 1), (4, 1, 1), (4, 1, 2), (5, 1, 2), (4, 2, 2), (5, 2, 1)]:
    close(f"T14 Bollobas |X|={X}, a={a_}, b={b_}", bollobas_max(X, a_, b_), comb(a_ + b_, a_) if X >= a_ + b_ else 0)

# ---- T15 drill: e > n^2/4 => some edge with d(u)+d(v) >= n+1 and a triangle ----
ok = True
for nv in range(2, 7):
    for E, adj in graphs(nv):
        if len(E) > nv * nv / 4:
            if max(len(adj[u]) + len(adj[v]) for u, v in E) < nv + 1: ok = False
            if not any(adj[u] & adj[v] for u, v in E): ok = False
true("T15 more than n^2/4 edges, n<=6", ok)

# ---- T16 drill: no element divides another in {1..2n} => at most n ----
ok = True
for nn in range(1, 8):
    U = list(range(1, 2 * nn + 1)); best = 0
    for mask in range(1 << len(U)):
        A = [U[i] for i in range(len(U)) if mask >> i & 1]
        if all(v % u for u, v in combinations(A, 2)): best = max(best, len(A))
    if best != nn: ok = False
true("T16 max divisor-antichain in {1..2n} is n (n<=7)", ok)

# ---- T17 drill decoy: 8-player tournament has at most 20 cyclic triangles ----
close("T17 naive book bound n(n^2-1)/24 at n=8", 8 * 63 / 24, 21)
mins = min(sum(comb(s, 2) for s in S) for S in __import__('itertools').combinations_with_replacement(range(8), 8) if sum(S) == 28)
close("T17 min sum C(s,2) over integer scores summing to 28", mins, 36)
close("T17 C(8,3) - 36", comb(8, 3) - 36, 20)
# construction: regular tournament on 0..6 (i beats i+1,i+2,i+3), vertex 7 beats 0,1,2 and loses to 3..6
beats = {(i, (i + k) % 7) for i in range(7) for k in (1, 2, 3)} | {(7, 0), (7, 1), (7, 2)} | {(j, 7) for j in range(3, 7)}
true("T17 construction is a tournament", all(((u, v) in beats) != ((v, u) in beats) for u, v in combinations(range(8), 2)))
cyc = sum(1 for u, v, w in combinations(range(8), 3)
          if sorted(sum((p, q) in beats for q in (u, v, w) if q != p) for p in (u, v, w)) == [1, 1, 1])
close("T17 construction has exactly 20 cyclic triangles", cyc, 20)
ident("T17 even n: C(n,3) - (n/2)(n/2-1)^2 = n(n^2-4)/24", n*(n-1)*(n-2)/6 - (n/2)*(n/2-1)**2 - n*(n**2-4)/24)
def max_cyclic(nv):
    pairs = list(combinations(range(nv), 2)); best = 0
    for mask in range(1 << len(pairs)):
        W = {(u, v) if mask >> i & 1 else (v, u) for i, (u, v) in enumerate(pairs)}
        c = sum(1 for u, v, w in combinations(range(nv), 3) if ((u, v) in W) == ((v, w) in W) == ((w, u) in W))
        best = max(best, c)
    return best
close("T17 n=4 max cyclic = n(n^2-4)/24", max_cyclic(4), 4 * 12 / 24)
close("T17 n=6 max cyclic = n(n^2-4)/24", max_cyclic(6), 6 * 32 / 24)

# ---- T18 drill: 10x10 board, adjacent cells differing by >= 6 (averaging along a path) ----
close("T18 ceil(99/18)", ceil(99 / 18), 6)
true("T18 Manhattan distance on 10x10 at most 18", max(abs(a - c) + abs(b_ - d) for a, b_, c, d in product(range(10), repeat=4)) == 18)
# small analogue 3x3 with 1..9: path <= 4 steps => some adjacent difference >= ceil(8/4)=2
ok = True
for p in permutations(range(1, 10)):
    g = [p[0:3], p[3:6], p[6:9]]
    md = max(max(abs(g[i][j] - g[i][j+1]) for i in range(3) for j in range(2)), max(abs(g[i][j] - g[i+1][j]) for i in range(2) for j in range(3)))
    if md < 2: ok = False
true("T18 3x3 analogue by brute force", ok)

# ---- T19 drill: Erdos--Ko--Rado via the cycle (n >= 2k) ----
def max_intersecting(nv, k):
    S = [frozenset(c) for c in combinations(range(nv), k)]
    best = 0
    def grow(cnt, rest):
        nonlocal best
        best = max(best, cnt)
        for i, A in enumerate(rest):
            if cnt + len(rest) - i <= best: return
            grow(cnt + 1, [B for B in rest[i+1:] if A & B])
    grow(0, S)
    return best
for nv, k in [(4, 2), (5, 2), (6, 2), (7, 2), (6, 3), (7, 3)]:
    close(f"T19 EKR n={nv}, k={k}: max = C(n-1,k-1)", max_intersecting(nv, k), comb(nv - 1, k - 1))
def arcs_lemma(nv, k):   # at most k pairwise-intersecting k-arcs on an n-cycle
    arcs = [frozenset((s + i) % nv for i in range(k)) for s in range(nv)]
    best = 0
    for mask in range(1 << nv):
        F = [arcs[i] for i in range(nv) if mask >> i & 1]
        if all(A & B for A, B in combinations(F, 2)): best = max(best, len(F))
    return best
true("T19 arc lemma: at most k intersecting arcs (n<=12, 2k<=n)", all(arcs_lemma(nv, k) == k for nv in range(4, 13) for k in range(1, nv // 2 + 1)))
close("T19 count: k (n-1)!/(k!(n-k)!) = C(n-1,k-1) at n=9,k=4", 4 * factorial(8) / (factorial(4) * factorial(5)), comb(8, 3))

# ---- T20 drill: incidences I <= m/2 + sqrt(m^2/4 + m n(n-1)) ----
ok = True
for _ in range(400):   # random points on a small grid, random lines through pairs of points
    P = list({(int(rng.integers(0, 4)), int(rng.integers(0, 4))) for _ in range(int(rng.integers(2, 10)))})
    L = set()
    for (p1, p2) in combinations(P, 2):
        A_, B_ = p2[1] - p1[1], p1[0] - p2[0]; g = math.gcd(A_, B_); A_, B_ = A_ // g, B_ // g
        if A_ < 0 or (A_ == 0 and B_ < 0): A_, B_ = -A_, -B_
        L.add((A_, B_, A_ * p1[0] + B_ * p1[1]))
    L = list(L); rng.shuffle(L); L = L[:int(rng.integers(1, len(L) + 1))]
    I = sum(1 for (A_, B_, C_) in L for q in P if A_ * q[0] + B_ * q[1] == C_)
    mm, nn = len(L), len(P)
    if I > mm / 2 + sqrt(mm * mm / 4 + mm * nn * (nn - 1)) + 1e-9: ok = False
true("T20 incidence bound on random configurations", ok)
mm = sp.Symbol('mm', positive=True)
ident("T20 equality: m=C(n,2) lines, I=2m", sp.simplify((mm/2 + sp.sqrt(mm**2/4 + 8*mm**2/4)) - 2*mm))
close("T20 equality: triangle n=3, m=3, I=6", 1.5 + sqrt(2.25 + 3 * 3 * 2), 6)

# ================= Olympiad problems (c4comb-o1 .. o7) =================
from math import exp as _exp
# o1 Canada 2009 P2: some rotation has >= 100 matches; sharp example
ok = True
for _ in range(300):
    big = rng.permutation([1]*100 + [0]*100); small = rng.permutation([1]*100 + [0]*100)
    m_ = [int((np.roll(small, r) == big).sum()) for r in range(200)]
    if max(m_) < 100 or sum(m_) != 200 * 100: ok = False
true("o1 Canada 2009: max over rotations >= 100, total = 200*100", ok)
big = np.array([1]*100 + [0]*100); small = np.array([1, 0] * 100)
true("o1 sharp: every rotation has exactly 100 matches", all(int((np.roll(small, r) == big).sum()) == 100 for r in range(200)))

# o2 IMO 1994 P1: brute force all admissible sets for n <= 14
ok = True; seen_eq = False
for nn in range(1, 15):
    for mask in range(1, 1 << nn):
        S = [i + 1 for i in range(nn) if mask >> i & 1]; Ss = set(S)
        if all((a + b2 > nn) or (a + b2 in Ss) for a in S for b2 in S):
            if 2 * sum(S) < len(S) * (nn + 1): ok = False
            if 2 * sum(S) == len(S) * (nn + 1) and len(S) == nn: seen_eq = True
true("o2 IMO 1994 P1: brute force n<=14, mean >= (n+1)/2", ok)
true("o2 equality for {1..n}", seen_eq)

# o3 USAMO 2000 P4: on k x k boards the maximum without a right triangle is 2k-2 (k=2..4), and the L-construction
def has_rt(cells):
    cs = set(cells)
    for (r, c) in cells:
        if any((r, c2) in cs for c2 in range(K_) if c2 != c) and any((r2, c) in cs for r2 in range(K_) if r2 != r): return True
    return False
ok = True
for K_ in (2, 3, 4):
    allc = [(r, c) for r in range(K_) for c in range(K_)]; best = 0
    for mask in range(1 << (K_ * K_)):
        cells = [allc[i] for i in range(K_ * K_) if mask >> i & 1]
        if len(cells) > best and not has_rt(cells): best = len(cells)
    if best != 2 * K_ - 2: ok = False
true("o3 USAMO 2000 P4: max coloured without right triangle = 2k-2 for k=2,3,4", ok)
K_ = 1000
Lc = [(0, c) for c in range(1, 1000)] + [(r, 0) for r in range(1, 1000)]
rows = {}; cols = {}
for (r, c) in Lc: rows[r] = rows.get(r, 0) + 1; cols[c] = cols.get(c, 0) + 1
true("o3 construction: 1998 squares, none has both a row-mate and a column-mate",
     len(Lc) == 1998 and all(rows[r] == 1 or cols[c] == 1 for (r, c) in Lc))

# o4 USAMO 2001 P1: chord bound, n >= 23, and the explicit 23-colour arrangement
true("o4 C(m,2) >= 2m-3 at all integers m in [0,50]", all(comb(m_, 2) >= 2 * m_ - 3 for m_ in range(51)))
true("o4 96-3n <= 28 forces n >= 23", min(n_ for n_ in range(1, 60) if 96 - 3 * n_ <= 28) == 23)
# brute force over count vectors: for n<=22 colours, balanced split of 48 has sum C(m,2) > 28
def min_pairs(ncol, tot=48):
    q, r = divmod(tot, ncol); return r * comb(q + 1, 2) + (ncol - r) * comb(q, 2)
true("o4 balanced minimum > 28 for n=1..22 and <= 28 for n=23", all(min_pairs(n_) > 28 for n_ in range(8, 23)) and min_pairs(23) <= 28)
BOX = [{1,4,10,11,15,19},{1,9,17,18,20,23},{2,3,4,9,14,21},{2,5,8,10,16,23},{3,5,6,11,13,18},{6,9,12,15,16,22},{7,10,13,14,20,22},{8,12,13,17,19,21}]
true("o4 arrangement: 8 boxes of 6 colours, 23 colours used, two boxes share <= 1 colour",
     all(len(b_) == 6 for b_ in BOX) and len(set().union(*BOX)) == 23 and all(len(p & q) <= 1 for p, q in combinations(BOX, 2)))

# o5 IMO 2001 P3: the counting
true("o5 2*6 = 12 < 21 (a contestant cannot cover everyone with rare problems)", 2 * 6 < 21)
true("o5 21*10 + 21*10 = 420 < 441 = 21^2", 21 * 10 * 2 < 21 ** 2)

# o6 Iran TST 2008: exact comparison and the estimate
true("o6 799*C(399,7) > 6*C(799,7)", 799 * comb(399, 7) > 6 * comb(799, 7))
ratio = comb(799, 7) / comb(399, 7)
true("o6 ratio C(799,7)/C(399,7) < 128 e^{28/786} < 133 < 799/6", ratio <= 128 * _exp(28 / 786) < 128 * (1 + 1/28 + 1/28**2) < 133 < 799 / 6)
true("o6 mean wins = 399 exactly", comb(799, 2) == 799 * 399)
true("o6 C(x,7) convex on integers: above the line through x=399,400",
     all(comb(x_, 7) >= comb(399, 7) + (x_ - 399) * comb(399, 6) for x_ in range(0, 800)))
# small analogue of the statement: random tournaments on 7 teams contain disjoint A, B of size 2 with A beating B
ok = True
pairs7 = list(combinations(range(7), 2))
for _ in range(3000):
    beat = {}
    for (i, j) in pairs7:
        if rng.random() < 0.5: beat[(i, j)] = True; beat[(j, i)] = False
        else: beat[(i, j)] = False; beat[(j, i)] = True
    found = any(sum(1 for T in range(7) if T not in S and all(beat[(T, s)] for s in S)) >= 2 for S in combinations(range(7), 2))
    if not found: ok = False
true("o6 analogue sampled tournaments on 7 teams contain A,B of size 2", ok)

# o7 IMO 2005 P6: exhaustive for n <= 4 contestants, and the residue argument for all n <= 200
P6 = list(combinations(range(6), 2))
sets = [s for s in range(64) if s != 63]
pairmask = np.array([[1 if (s >> a & 1 and s >> b_ & 1) else 0 for (a, b_) in P6] for s in sets])
five = np.array([bin(s).count('1') == 5 for s in sets])
ok = True
from itertools import combinations_with_replacement as _cwr
for nn in range(1, 5):
    need = 2 * nn // 5 + 1   # strictly more than 2n/5
    for combo in _cwr(range(len(sets)), nn):
        cnt = pairmask[list(combo)].sum(0)
        if cnt.min() >= need and five[list(combo)].sum() < 2: ok = False; break
true("o7 IMO 2005 P6: exhaustive for n<=4 contestants", ok)
# residue step: for 2n+1=5c, the five Q != P share epsilon and differ from epsilon_P
ok = True
for c_ in range(1, 200):
    eQ = [e_ for e_ in (0, 1) if (5 * c_ + e_ - 4) % 3 == 0]; eP = [e_ for e_ in (0, 1) if (5 * c_ + e_) % 3 == 0]
    counts = {5 * a_ + b2 for a_ in eQ for b2 in eP}
    if 2 in counts: ok = False
true("o7 residue argument: number of problems with epsilon=1 is never 2", ok)
true("o7 deficits 6-C(k,2) for k<=4 lie in {0,3,5,6}", {6 - comb(k_, 2) for k_ in range(5)} == {0, 3, 5, 6})

finish()
