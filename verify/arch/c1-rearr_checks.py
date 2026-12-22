import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section c1-rearr (rearrangement inequality)
from itertools import permutations, combinations
a, b, c = sp.symbols('a b c', positive=True)
P = pos3()

# ---- T01: a^3/b + b^3/c + c^3/a >= a^2+b^2+c^2 ; general a^p/b^q >= sum a^{p-q}
chk("T01", lambda a,b,c: a**3/b+b**3/c+c**3/a-(a*a+b*b+c*c), P)
for (pp, qq) in ((2, 1), (4, 1), (5, 3), (2.5, 0.5), (3, 3)):
    chk(f"T01 variation p={pp} q={qq}", lambda a,b,c, pp=pp, qq=qq: a**pp/b**qq+b**pp/c**qq+c**pp/a**qq-(a**(pp-qq)+b**(pp-qq)+c**(pp-qq)), P)
# equality lemma: cyclic-shift pairing equal to sorted pairing forces all equal (brute check on small integer triples/quads)
okL = True
for n in (3, 4, 5):
    for v in np.ndindex(*(3,)*n):
        x = np.array(v, float) + 1
        if abs((x**3/np.roll(x, -1)).sum() - (x**2).sum()) < 1e-12: okL &= len(set(v)) == 1
true("T01 equality lemma (n=3,4,5, values 1..3)", okL)
# ---- T02: sum x_i^2/x_{i+1} >= sum x_i
for n in (2, 4, 7):
    X = pos(n, 60000)
    chk(f"T02 n={n}", lambda *cols: (lambda Y: (Y**2/np.roll(Y, -1, axis=1)).sum(1)-Y.sum(1))(np.column_stack(cols)), X)
# ---- T03: a^3b+b^3c+c^3a >= abc(a+b+c)
chk("T03", lambda a,b,c: a**3*b+b**3*c+c**3*a-a*b*c*(a+b+c), P)
ident("T03 division", (a**3*b+b**3*c+c**3*a)/(a*b*c)-(a**2/c+b**2/a+c**2/b))
# ---- T04 (P1 hidden): sum (x+y)^2/(y+z) >= 2(x+y+z)
chk("T04", lambda x,y,z: (x+y)**2/(y+z)+(y+z)**2/(z+x)+(z+x)**2/(x+y)-2*(x+y+z), P)

# ---- T05: sum a^3/(b^2+c^2) >= (a+b+c)/2 ; step (b^3+c^3)/(b^2+c^2) >= (b+c)/2
chk("T05", lambda a,b,c: a**3/(b*b+c*c)+b**3/(c*c+a*a)+c**3/(a*a+b*b)-(a+b+c)/2, P)
ident("T05 step identity", 2*(b**3+c**3)-(b+c)*(b**2+c**2)-(b+c)*(b-c)**2)
for k in (1, 2, 4, 6):
    chk(f"T05 variation k={k}", lambda a,b,c, k=k: a**(k+1)/(b**k+c**k)+b**(k+1)/(c**k+a**k)+c**(k+1)/(a**k+b**k)-(a+b+c)/2, P)
# ---- T06: 2 sum a^3 >= sym a^2b
chk("T06", lambda a,b,c: 2*(a**3+b**3+c**3)-(a*a*b+a*a*c+b*b*a+b*b*c+c*c*a+c*c*b), P)
# ---- T07: reals: sum x_i x_{i+1} <= sum x_i^2
for n in (2, 3, 6):
    X = reals(n, 60000)
    chk(f"T07 n={n} reals", lambda *cols: (lambda Y: (Y**2).sum(1)-(Y*np.roll(Y, -1, axis=1)).sum(1))(np.column_stack(cols)), X)
# ---- T16: reals (sum x)^2 <= n sum x^2
for n in (2, 3, 6):
    X = reals(n, 60000)
    chk(f"T16 n={n} reals", lambda *cols, n=n: (lambda Y: n*(Y**2).sum(1)-Y.sum(1)**2)(np.column_stack(cols)), X)

# ---- T08: queue: shortest first minimises total completion time; total = sum (n-k+1) t_sigma(k)
ok = True
for trial in range(300):
    n = int(rng.integers(2, 7)); tt = rng.exponential(1, n)
    best = min(permutations(range(n)), key=lambda s: sum(np.cumsum(tt[list(s)])))
    ok &= np.allclose(tt[list(best)], np.sort(tt))
    s = list(rng.permutation(n)); ok &= abs(np.cumsum(tt[s]).sum() - sum((n-k)*tt[s[k]] for k in range(n))) < 1e-9
true("T08 queue: sorted order is optimal; completion-time formula", ok)
# ---- T09: opposite pairing minimises the spread of the pair sums x_i + y_sigma(i)
ok7 = True
for trial in range(300):
    n = int(rng.integers(2, 7)); xv = np.sort(rng.normal(size=n)); yv = np.sort(rng.normal(size=n))
    def spread(s): z = xv + yv[list(s)]; return ((z - z.mean())**2).sum()
    best = spread(range(n-1, -1, -1))
    for s in permutations(range(n)): ok7 &= spread(s) >= best - 1e-12
true("T09 opposite pairing minimises spread of pair sums", ok7)
ident("T09 spread identity", sum((sp.Symbol(f's{i}') - sum(sp.Symbol(f's{j}') for j in range(3))/3)**2 for i in range(3))
      - (sum(sp.Symbol(f's{i}')**2 for i in range(3)) - 3*(sum(sp.Symbol(f's{j}') for j in range(3))/3)**2))
# ---- (p25, IMO 1975, used in T10): sorted pairing minimises sum (x_i - z_i)^2
# ---- T10: convex phi: sorted pairing minimises sum phi(x_i - y_sigma(i))
phis = [lambda u: u*u, lambda u: np.abs(u), lambda u: np.exp(u), lambda u: np.maximum(u, 0)**3, lambda u: np.abs(u-0.3)**1.5]
ok8 = ok9 = True
for trial in range(300):
    n = int(rng.integers(2, 7)); xv = np.sort(rng.normal(size=n)); yv = np.sort(rng.normal(size=n))
    sorted_cost = [phi(xv-yv).sum() for phi in phis]
    for s in permutations(range(n)):
        z = yv[list(s)]
        ok8 &= ((xv-z)**2).sum() >= ((xv-yv)**2).sum() - 1e-12
        for phi, sc in zip(phis, sorted_cost): ok9 &= phi(xv-z).sum() >= sc - 1e-12
true("T10 (p25 case) sum (x-z)^2 minimal at sorted pairing", ok8)
true("T10 convex cost minimal at sorted pairing", ok9)
chk("T10 two-element exchange (x<x', y<y', phi=|.|^1.5)", lambda x, dx, y: (lambda xp, dy: (np.abs(x-y-dy)**1.5 + np.abs(xp-y)**1.5)
    - (np.abs(x-y)**1.5 + np.abs(xp-y-dy)**1.5))(x+dx, dx*0.7+0.1), np.column_stack([reals(1)[:, 0], np.abs(reals(1)[:, 0]), reals(1)[:, 0]]))
# ---- T11: prod (a_i + b_sigma(i)) maximised by opposite order, minimised by same order
ok = True
for trial in range(300):
    n = int(rng.integers(2, 7)); av = np.sort(rng.exponential(1, n)); bv = np.sort(rng.exponential(1, n))
    vals = [np.prod(av + bv[list(s)]) for s in permutations(range(n))]
    ok &= abs(max(vals) - np.prod(av + bv[::-1])) < 1e-9*max(vals) and abs(min(vals) - np.prod(av + bv)) < 1e-9*max(vals)
true("T11 product of sums: opposite max, same min", ok)
ident("T11 exchange identity", sp.expand((a+sp.Symbol('B'))*(sp.Symbol('A')+b)-(a+b)*(sp.Symbol('A')+sp.Symbol('B'))
      -(sp.Symbol('A')-a)*(sp.Symbol('B')-b)))
# ---- T18: prod (k + sigma(k)) <= (n+1)^n
ok = True
for n in range(1, 8):
    ok &= max(np.prod([k+1+s[k] for k in range(n)]) for s in permutations(range(1, n+1))) == (n+1)**n
true("T18 max prod (k+sigma(k)) = (n+1)^n, n<=7", ok)

# ---- T12: permutation: sum_{k<n} a_k/a_{k+1} >= sum k/(k+1), equality iff identity
ok = True
for n in range(2, 9):
    target = sum(k/(k+1) for k in range(1, n))
    vals = {s: sum(s[k]/s[k+1] for k in range(n-1)) for s in permutations(range(1, n+1))}
    m = min(vals.values()); argm = [s for s, v in vals.items() if abs(v-m) < 1e-12]
    ok &= abs(m-target) < 1e-12 and argm == [tuple(range(1, n+1))]
true("T12 min and unique minimiser, n<=8", ok)
# ---- T13: distinct positive integers: sum (n+1-k) a_k >= n(n+1)(n+2)/6 ; T14: prod a_k^{1/k} >= prod k^{1/k}
ok12 = ok13 = True
for n in range(1, 6):
    for S in combinations(range(1, n+4), n):
        for s in permutations(S):
            ok12 &= sum((n-k)*s[k] for k in range(n)) >= n*(n+1)*(n+2)//6
            l = sum(math.log(s[k])/(k+1) for k in range(n)); r = sum(math.log(k+1)/(k+1) for k in range(n))
            ok13 &= l >= r - 1e-12 and (abs(l-r) > 1e-12 or s == tuple(range(1, n+1)))
true("T13 distinct integers weighted sum (n<=5, values <=n+3)", ok12)
true("T14 product of roots with equality iff a_k=k", ok13)
ident("T13 sum (n+1-k)k", sp.summation((sp.Symbol('n')+1-sp.Symbol('k'))*sp.Symbol('k'), (sp.Symbol('k'), 1, sp.Symbol('n')))
      - sp.Symbol('n')*(sp.Symbol('n')+1)*(sp.Symbol('n')+2)/6)

# ---- T15 decoy: reals: sum a^3 >= sum a^2 b fails; sum a^4 >= sum a^3 b holds
av, bv, cv = 1, -2, 0
true("T15 counterexample (1,-2,0) to sum a^3 >= sum a^2b", av**3+bv**3+cv**3 < av*av*bv+bv*bv*cv+cv*cv*av, "-7 < -2")
R = reals(3)
chk("T15 reals sum a^4 >= sum a^3 b", lambda a,b,c: a**4+b**4+c**4-(a**3*b+b**3*c+c**3*a), R)
chk("T15 nonneg sum a^3 >= sum a^2 b", lambda a,b,c: a**3+b**3+c**3-(a*a*b+b*b*c+c*c*a), nonneg3())
# ---- T17: a^3+b^3+c^3 >= a^2b+b^2c+c^2a >= 3abc
chk("T17 second step", lambda a,b,c: a*a*b+b*b*c+c*c*a-3*a*b*c, P)
# ---- T19: a^p b^q + b^p c^q + c^p a^q <= sum a^{p+q}, p,q>=0
for (pp, qq) in ((1, 1), (2, 1), (3, 1), (1, 3), (2.5, 0.7), (0.3, 2)):
    chk(f"T19 p={pp} q={qq}", lambda a,b,c, pp=pp, qq=qq: a**(pp+qq)+b**(pp+qq)+c**(pp+qq)-(a**pp*b**qq+b**pp*c**qq+c**pp*a**qq), P)
# ---- Olympiad problems
# O3 ISL 2005 A3: p+q+r+s=9, sum squares 21 => sorted (p>=q>=r>=s) gives pq-rs >= 2
def quad_samples(N=200000):
    out = []
    X = rng.normal(size=(N, 4)); X -= X.mean(1, keepdims=True)
    X *= np.sqrt((21 - 81/4) / (X**2).sum(1, keepdims=True)); X += 9/4
    return -np.sort(-X, 1)
Q = quad_samples()
close("O3 constraint sum", float(Q.sum(1).mean()), 9); close("O3 constraint squares", float((Q**2).sum(1).mean()), 21)
true("O3 pq-rs >= 2 for sorted quadruple", np.all(Q[:,0]*Q[:,1]-Q[:,2]*Q[:,3] >= 2-1e-9), f"min={np.min(Q[:,0]*Q[:,1]-Q[:,2]*Q[:,3]):.6f}")
true("O3 pq+rs is the largest pairing", np.all((Q[:,0]*Q[:,1]+Q[:,2]*Q[:,3] >= Q[:,0]*Q[:,2]+Q[:,1]*Q[:,3]-1e-9) & (Q[:,0]*Q[:,2]+Q[:,1]*Q[:,3] >= Q[:,0]*Q[:,3]+Q[:,1]*Q[:,2]-1e-9)))
true("O3 x=p+q >= 5", np.all(Q[:,0]+Q[:,1] >= 5-1e-9))
close("O3 equality (3,2,2,2)", 3*2-2*2, 2); close("O3 (3,2,2,2) squares", 9+4+4+4, 21)
p_, q_, r_, s_ = sp.symbols('p q r s')
ident("O3 exchange 1", (p_*q_+r_*s_)-(p_*r_+q_*s_)-(p_-s_)*(q_-r_))
ident("O3 exchange 2", (p_*r_+q_*s_)-(p_*s_+q_*r_)-(p_-q_)*(r_-s_))
ident("O3 2(pq-rs) identity", 2*(p_*q_-r_*s_) - ((p_+q_)**2-(r_+s_)**2-(p_**2+q_**2+r_**2+s_**2)+2*(r_**2+s_**2)))
# O2 Balkan 1994: max sum |s_i - s_{i+1}| = floor(n^2/2) - 1 (brute force) and the explicit orders
def cost(sq): return sum(abs(sq[i]-sq[i+1]) for i in range(len(sq)-1))
for n in range(2, 10):
    best = max(cost(pm) for pm in permutations(range(1, n+1)))
    true(f"O2 brute force n={n}", best == n*n//2-1, f"{best}")
for n in range(2, 40):
    m = n//2
    if n % 2 == 0:
        seq = [m]; hi = list(range(2*m, m+1, -1)); lo = list(range(1, m))
        for h, l in zip(hi, lo): seq += [h, l]
        seq += [m+1]
    else:
        seq = [m+1]; lo = list(range(1, m+1)); hi = list(range(2*m+1, m+2, -1))
        for i, l in enumerate(lo):
            seq.append(l)
            if i < len(hi): seq.append(hi[i])
        seq += [m+2]
    true(f"O2 construction n={n}", sorted(seq) == list(range(1, n+1)) and cost(seq) == n*n//2-1)
# O1 Canada 1999: x+y+z=1, x,y,z>=0: x^2y+y^2z+z^2x <= 4/27, equality at cyclic shifts of (2/3,1/3,0)
Z3 = norm_sum(nonneg3(), 1.0)
chk("O3", lambda x,y,z: 4/27-(x*x*y+y*y*z+z*z*x), Z3)
Zb = rng.dirichlet([0.3, 0.3, 0.3], 200000)
true("O1 near boundary", np.all(4/27-(Zb[:,0]**2*Zb[:,1]+Zb[:,1]**2*Zb[:,2]+Zb[:,2]**2*Zb[:,0]) >= -1e-12))
close("O1 equality", (2/3)**2*(1/3), 4/27); close("O1 other orientation", (1/3)**2*(2/3), 2/27)
S3 = -np.sort(-Z3, 1)
true("O1 sorted pairing bound", np.all(S3[:,0]**2*S3[:,1]+S3[:,0]*S3[:,1]*S3[:,2]+S3[:,1]*S3[:,2]**2 - (Z3[:,0]**2*Z3[:,1]+Z3[:,1]**2*Z3[:,2]+Z3[:,2]**2*Z3[:,0]) >= -1e-12))
finish()
