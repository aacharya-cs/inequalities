import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section 1.1 (Introduction): completing squares, mean/spread, lifts, factoring, absolute values.
a, b, c, d, x, y, z, k, n = sp.symbols('a b c d x y z k n', real=True)
R3 = reals(3); R4 = reals(4); R2 = reals(2)

# T01 cascade of squares
f01 = x**2 + 2*y**2 + 2*z**2 - 2*x*y - 2*y*z - 2*z
ident("T01 identity", f01 - ((x - y)**2 + (y - z)**2 + (z - 1)**2 - 1))
chk("T01 f>=-1", lambda x, y, z: x**2 + 2*y**2 + 2*z**2 - 2*x*y - 2*y*z - 2*z + 1, R3)
close("T01 value at (1,1,1)", f01.subs({x: 1, y: 1, z: 1}), -1)
ident("T01 variation unbounded (coeff 1)", (x**2 + 2*y**2 + z**2 - 2*x*y - 2*y*z - 2*z).subs({x: z, y: z}) + 2*z)

# T02 a^2+ab+b^2 >= 3(a+b-1)
ident("T02 identity", a**2 + a*b + b**2 - 3*(a + b - 1) - ((a + (b - 3) / 2)**2 + sp.Rational(3, 4) * (b - 1)**2))
chk("T02", lambda a, b: a**2 + a*b + b**2 - 3*(a + b - 1), R2)
close("T02 equality", (a**2 + a*b + b**2 - 3*(a + b - 1)).subs({a: 1, b: 1}), 0)

# T03 largest k with a^2+b^2+c^2+d^2 >= k(ab+bc+cd): k = sqrt5 - 1
al = (sp.sqrt(5) - 1) / 2
ident("T03 alpha^2+alpha=1", al**2 + al - 1)
ident("T03 SOS identity", a**2 + b**2 + c**2 + d**2 - 2*al*(a*b + b*c + c*d)
      - ((a - al*b)**2 + (d - al*c)**2 + al*(b - c)**2))
K3 = math.sqrt(5) - 1
chk("T03 k=sqrt5-1", lambda a, b, c, d: a*a + b*b + c*c + d*d - K3*(a*b + b*c + c*d), R4)
A3 = float(al)
close("T03 equality at (alpha,1,1,alpha)", (2*A3**2 + 2) - K3*(2*A3 + 1), 0)
# no larger k: the ratio at that point equals K3
close("T03 sharp ratio", (2*A3**2 + 2) / (2*A3 + 1), K3)
# numeric max of the ratio over random samples does not exceed K3
X = R4; num = X[:, 0]*X[:, 1] + X[:, 1]*X[:, 2] + X[:, 2]*X[:, 3]; den = (X**2).sum(1)
true("T03 sampled max ratio <= sqrt5-1", (num / den).max() <= K3 + 1e-9, f"{(num/den).max():.6f}")

# T04 Sum x^2 + k Sum xy >= 0 iff -1<=k<=2
F = x**2 + y**2 + z**2 + k*(x*y + y*z + z*x)
ident("T04 mean/spread identity", F - ((1 + k) / 3 * (x + y + z)**2 + (2 - k) / 6 * ((x - y)**2 + (y - z)**2 + (z - x)**2)))
for kk in (-1, 0, 1, 2):
    chk(f"T04 k={kk}", lambda x, y, z, kk=kk: x*x + y*y + z*z + kk*(x*y + y*z + z*x), R3)
close("T04 k=-1.01 fails at (1,1,1)", min(0, 3 + 3*(-1.01)), 3 + 3*(-1.01))
true("T04 k=-1.01 negative", 3 + 3*(-1.01) < 0)
true("T04 k=2.01 negative at (1,-1,0)", 2 - 2.01 < 0)
# n-variable variation: -2/(n-1) <= k <= 2
for nn in (4, 5):
    S = sp.symbols('s1:%d' % (nn + 1), real=True)
    Sx = sum(S); Q = sum(s**2 for s in S); E2 = sum(S[i]*S[j] for i in range(nn) for j in range(i + 1, nn))
    D = sum((S[i] - S[j])**2 for i in range(nn) for j in range(i + 1, nn))
    ident(f"T04 variation n={nn}", Q + k*E2 - (Sx**2*(2 + k*(nn - 1)) / (2*nn) + D*(2 - k) / (2*nn)))

# T05 5x^2+8xy+5y^2+2x-2y+2 >= 0
u, v = sp.symbols('u v', real=True)
ident("T05 rotation", (5*x**2 + 8*x*y + 5*y**2 + 2*x - 2*y + 2).subs({x: (u + v)/2, y: (u - v)/2}) - (sp.Rational(9, 2)*u**2 + (v + 2)**2/2))
chk("T05", lambda x, y: 5*x*x + 8*x*y + 5*y*y + 2*x - 2*y + 2, R2)
close("T05 equality (-1,1)", (5*x**2 + 8*x*y + 5*y**2 + 2*x - 2*y + 2).subs({x: -1, y: 1}), 0)

# T06 sum a^2 - sum ab >= 3/4 (a-b)^2
ident("T06 two-variable mean/spread", (b - c)**2 + (c - a)**2 - ((a - b)**2/2 + (a + b - 2*c)**2/2))
chk("T06", lambda a, b, c: a*a + b*b + c*c - a*b - b*c - c*a - 0.75*(a - b)**2, R3)
close("T06 equality (0,2,1)", (a**2 + b**2 + c**2 - a*b - b*c - c*a - sp.Rational(3, 4)*(a - b)**2).subs({a: 0, b: 2, c: 1}), 0)

# T07 a^8+b^8+c^8 >= a^2b^2c^2(ab+bc+ca)
chk("T07", lambda a, b, c: a**8 + b**8 + c**8 - a*a*b*b*c*c*(a*b + b*c + c*a), reals(3, s=2))
chk("T07 lift 1", lambda a, b, c: a**8 + b**8 + c**8 - (a**4*b**4 + b**4*c**4 + c**4*a**4), reals(3, s=2))
ident("T07 lift 2 rhs", (a**2*b**2)*(b**2*c**2) + (b**2*c**2)*(c**2*a**2) + (c**2*a**2)*(a**2*b**2) - a**2*b**2*c**2*(a**2 + b**2 + c**2))
ident("T07 equality a=b=c", (a**8 + b**8 + c**8 - a**2*b**2*c**2*(a*b + b*c + c*a)).subs({b: a, c: a}))

true("T07 odd analogue fails at (-1,0,0)", (-1)**5 < 0)

# T08 sum 1/a^2 >= (a+b+c)/abc
P3 = pos3()
chk("T08", lambda a, b, c: 1/a**2 + 1/b**2 + 1/c**2 - (a + b + c)/(a*b*c), P3)
ident("T08 rhs", (a + b + c)/(a*b*c) - (1/(a*b) + 1/(b*c) + 1/(c*a)))

# T09 xy+yz+zx = xyz => xyz >= 3(x+y+z) and x+y+z >= 9
Xp = pos3()
# parametrise: pick x,y with x+y<xy, solve z = xy/(xy-x-y)
xs, ys = Xp[:, 0], Xp[:, 1]; m = xs*ys - xs - ys > 1e-9
xs, ys = xs[m], ys[m]; zs = xs*ys/(xs*ys - xs - ys)
true("T09 constraint holds", np.abs(xs*ys + ys*zs + zs*xs - xs*ys*zs).max() / (xs*ys*zs).max() < 1e-9)
g1 = (xs*ys*zs - 3*(xs + ys + zs)) / (xs*ys*zs)
true("T09 xyz>=3(x+y+z) sampled", g1.min() >= -1e-9, f"min={g1.min():.3e}")
true("T09 x+y+z>=9 sampled", (xs + ys + zs - 9).min() >= -1e-7, f"min={(xs + ys + zs - 9).min():.3e}")
close("T09 equality (3,3,3) constraint", 3*9, 27)
close("T09 equality value", 3*(3 + 3 + 3), 27)
chk("T09 lift (q^2>=3pr)", lambda a, b, c: (a*b + b*c + c*a)**2 - 3*a*b*c*(a + b + c), P3)

# T10 a/sqrt b + b/sqrt a >= sqrt a + sqrt b
ident("T10 factor", x**2/y + y**2/x - x - y - (x + y)*(x - y)**2/(x*y))
chk("T10", lambda a, b, c: a/np.sqrt(b) + b/np.sqrt(a) - np.sqrt(a) - np.sqrt(b), P3)
ident("T10 variation", x**3/y + y**3/x - x**2 - y**2 - (x - y)**2*(x**2 + x*y + y**2)/(x*y))

# T11 (a+b)(a^n+b^n) <= 2(a^{n+1}+b^{n+1})
ident("T11 factor", 2*(a**(n + 1) + b**(n + 1)) - (a + b)*(a**n + b**n) - (a - b)*(a**n - b**n))
for nn in (0.5, 1, 2, 3.7):
    # homogeneous of degree n+1: normalise by max(a,b)^(n+1) to avoid cancellation error
    chk(f"T11 n={nn}", lambda a, b, c, nn=nn: (2*(a**(nn + 1) + b**(nn + 1)) - (a + b)*(a**nn + b**nn)) / np.maximum(a, b)**(nn + 1), P3)
chk("T11 n<0 reverses", lambda a, b, c: (a + b)*(a**-1.5 + b**-1.5) - 2*(a**-0.5 + b**-0.5), P3)

# T12 a>=b>=c: a^2b+b^2c+c^2a >= ab^2+bc^2+ca^2
ident("T12 factor", a**2*b + b**2*c + c**2*a - a*b**2 - b*c**2 - c*a**2 - (a - b)*(b - c)*(a - c))
S = -np.sort(-reals(3), axis=1)
chk("T12 ordered", lambda a, b, c: a*a*b + b*b*c + c*c*a - a*b*b - b*c*c - c*a*a, S)
true("T12 false unordered (0,1,2)", (0*0*1 + 1*1*2 + 2*2*0) - (0*1*1 + 1*2*2 + 2*0*0) < 0)

# T13 n a^{n-1}(b-a) < b^n - a^n < n b^{n-1}(b-a), 0<a<b
for nn in (2, 3, 5, 8):
    ident(f"T13 factor n={nn}", b**nn - a**nn - (b - a)*sum(b**(nn - 1 - j)*a**j for j in range(nn)))
    AB = np.sort(pos(2), axis=1); AB = AB[AB[:, 1] > AB[:, 0]*(1 + 1e-6)]
    AB = AB[AB[:, 1] < 50]
    chk(f"T13 lower n={nn}", lambda a, b, nn=nn: (b**nn - a**nn) - nn*a**(nn - 1)*(b - a), AB)
    chk(f"T13 upper n={nn}", lambda a, b, nn=nn: nn*b**(nn - 1)*(b - a) - (b**nn - a**nn), AB)

# T14 |x+1|+|2x-1|+|3x-2| >= 2, equality on [1/2,2/3]
g14 = lambda t: abs(t + 1) + abs(2*t - 1) + abs(3*t - 2)
T = np.linspace(-5, 5, 200001)
close("T14 min", g14(T).min(), 2)
for t in (0.5, 0.6, 2/3): close(f"T14 value at {t:.3f}", g14(t), 2)
true("T14 strict outside", g14(0.49) > 2 and g14(0.67) > 2)

# T15 |x-1|+|x-y|+|y-2| >= 1, equality iff 1<=x<=y<=2
chk("T15", lambda x, y: abs(x - 1) + abs(x - y) + abs(y - 2) - 1, R2)
close("T15 equality (1.3,1.7)", abs(1.3 - 1) + abs(1.3 - 1.7) + abs(1.7 - 2), 1)
true("T15 strict (1.7,1.3)", abs(1.7 - 1) + abs(1.7 - 1.3) + abs(1.3 - 2) > 1)

# T16 sqrt(x^2-6x+9)+sqrt(4x^2+4x+1) >= 7/2 at x=-1/2
g16 = lambda t: np.sqrt(t*t - 6*t + 9) + np.sqrt(4*t*t + 4*t + 1)
close("T16 min", g16(T).min(), 3.5)
close("T16 at -1/2", g16(-0.5), 3.5)
true("T16 unique", g16(-0.49) > 3.5 and g16(-0.51) > 3.5)

# T17 sum_{k=1}^{100} |kx-1| min 2920/71 at x=1/71
K = np.arange(1, 101)
g17 = lambda t: np.abs(K*t - 1).sum()
close("T17 value at 1/71", g17(1/71), sp.Rational(2920, 71))
grid = np.concatenate([np.linspace(0, 0.05, 200001), 1/K])
true("T17 grid min attained at 1/71", min(g17(t) for t in grid[::50]) >= g17(1/71) - 1e-9 and min(g17(1/kk) for kk in K) == g17(1/71))
true("T17 slopes", 5050 - 70*71 > 0 and 5050 - 71*72 < 0)
true("T17 median copies", sum(range(72, 101)) < 2525 and sum(range(71, 101)) >= 2526, f"{sum(range(72,101))},{sum(range(71,101))}")
close("T17 exact sum", sum(sp.Abs(sp.Rational(kk, 71) - 1) for kk in range(1, 101)), sp.Rational(2920, 71))

# T18 decoy: x^2+y^2+z^2 >= 2(xy+yz-zx)
ident("T18 one square", x**2 + y**2 + z**2 - 2*(x*y + y*z - z*x) - (x - y + z)**2)
close("T18 equality (1,2,1)", (x**2 + y**2 + z**2 - 2*(x*y + y*z - z*x)).subs({x: 1, y: 2, z: 1}), 0)
true("T18 (1,1,1) not equality", 3 - 2*(1 + 1 - 1) > 0)

# T19 x^4+y^4+8 >= 8xy
ident("T19 SOS", x**4 + y**4 + 8 - 8*x*y - ((x**2 - y**2)**2 + 2*(x*y - 2)**2))
chk("T19", lambda x, y: x**4 + y**4 + 8 - 8*x*y, reals(2, s=3))
r2 = math.sqrt(2)
close("T19 equality sqrt2", r2**4*2 + 8 - 8*2, 0)

# T20 x^n - n x + n - 1 >= 0, x>=0
for nn in (2, 3, 4, 7):
    ident(f"T20 factor n={nn}", x**nn - nn*x + nn - 1 - sum((x - 1)*(x**j - 1) for j in range(1, nn)))
    chk(f"T20 n={nn}", lambda a, b, c, nn=nn: np.minimum(a, 20)**nn - nn*np.minimum(a, 20) + nn - 1, nonneg3())

# T21 Hlawka for reals
def hl(a, b, c): return abs(a) + abs(b) + abs(c) + abs(a + b + c) - abs(a + b) - abs(b + c) - abs(c + a)
chk("T21 Hlawka", hl, R3)
Z = rng.integers(-3, 4, (20000, 3)).astype(float)
def pred(a, b, c):
    if a == 0 or b == 0 or c == 0: return True
    s = np.sign([a, b, c])
    if abs(s.sum()) == 3: return True
    odd = [t for t, sg in zip((a, b, c), s) if (sg > 0) != (s.sum() > 0)][0]
    others = sum(abs(t) for t in (a, b, c)) - abs(odd)
    return abs(odd) >= others
ok = all((abs(hl(*r)) < 1e-12) == pred(*r) for r in Z)
true("T21 equality characterisation (integer grid)", ok)


# ---- Olympiad problems ----
A_, B_, C_, X_, Y_, Z_, T_ = sp.symbols('A_ B_ C_ X_ Y_ Z_ T_', real=True)
# O1 Canada 2012
ident("O1 Canada2012 identity", X_**2 + X_*Y_**2 + X_*Y_*Z_**2 - 4*X_*Y_*Z_ + 4 - ((X_-2)**2 + X_*(Y_-2)**2 + X_*Y_*(Z_-2)**2))
chk("O1 Canada2012", lambda x, y, z: x**2 + x*y**2 + x*y*z**2 - 4*x*y*z + 4, pos(3))
close("O1 equality (2,2,2)", 4 + 2*4 + 2*2*4 - (4*8 - 4), 0)
# O2 APMO 1995: sum of chain = sum (sqrt y - 1)^2 ; x_n = n works; random perturbations fail
ident("O2 square", (T_**2 + 1 - 2*T_) - (T_ - 1)**2)
def apmo95_ok(xs):
    n = len(xs)
    for i in range(1, n):          # i = n index (1-based) 1..1994
        r = xs[i-1] - i + 1
        if r < 0 or 2*math.sqrt(r) < xs[i] - i + 1 - 1e-12: return False
    r = xs[n-1] - (n - 1)
    return r >= 0 and 2*math.sqrt(r) >= xs[0] + 1 - 1e-12
true("O2 x_n=n is a solution", apmo95_ok([float(i) for i in range(1, 1996)]))
bad = 0
for _ in range(2000):
    xs = [i + rng.normal(0, 0.05) for i in range(1, 1996)]
    bad += apmo95_ok(xs)
true("O2 perturbed sequences fail", bad == 0, f"{bad} accepted")
# O3 Canada 2017
Xe = A_/(B_-C_); Ye = B_/(C_-A_); Ze = C_/(A_-B_)
ident("O3 XY+YZ+ZX=-1", Xe*Ye + Ye*Ze + Ze*Xe + 1)
ident("O3 numerator identity", A_*B_*(A_-B_) + B_*C_*(B_-C_) + C_*A_*(C_-A_) + (A_-B_)*(B_-C_)*(C_-A_))
ident("O3 X+Y+Z numerator = -Schur", sp.together((Xe+Ye+Ze)*(A_-B_)*(B_-C_)*(C_-A_)) + (A_*(A_-B_)*(A_-C_) + B_*(B_-A_)*(B_-C_) + C_*(C_-A_)*(C_-B_)))
ident("O3 two-term grouping", A_*(A_-B_)*(A_-C_) + B_*(B_-A_)*(B_-C_) - (A_-B_)**2*(A_+B_-C_))
P = nonneg3()
chk("O3 Canada2017 >2", lambda a, b, c: a**2/(b-c)**2 + b**2/(c-a)**2 + c**2/(a-b)**2 - 2, P)
t = 1 + 1e-4
close("O3 near-sharp (0,1,t)", 1/t**2 + t**2, 2, tol=1e-6)
# O4 USAJMO 2012
ident("O4 factor", 36*(A_**3 + 3*B_**3) - (5*A_ + B_)*(25*B_**2 - A_**2) - (A_ - B_)**2*(41*A_ + 83*B_))
chk("O4 two-variable bound", lambda a, b: (a**3 + 3*b**3)/(5*a + b) - (25*b**2 - a**2)/36, pos(2))
chk("O4 USAJMO2012", lambda a, b, c: (a**3+3*b**3)/(5*a+b) + (b**3+3*c**3)/(5*b+c) + (c**3+3*a**3)/(5*c+a) - sp.Rational(2,3).__float__()*(a*a+b*b+c*c), pos(3))
# O5 USAJMO 2014
ident("O5 (t-1)^5", T_**3*(T_**2 - 5*T_ + 10) - (10*T_**2 - 5*T_ + 1) - (T_ - 1)**5)
G1 = 1 + np.exp(rng.uniform(-6, 3, (N, 3)))
def j14(a, b, c):
    f = lambda u, v: (10*u*u - 5*u + 1)/(v*v - 5*v + 10)
    return a*b*c - np.minimum(np.minimum(f(a, b), f(b, c)), f(c, a))
chk("O5 USAJMO2014", j14, G1)
close("O5 equality (1,1,1)", j14(np.array([1.0]), np.array([1.0]), np.array([1.0]))[0], 0)
# O6 USAMO 2018
ident("O6 factor", 4*T_**3 + 2*(4*T_ - 1) + 3 - (4*T_ - 1)**2 - 4*T_*(T_ - 2)**2)
# sample a,b>0 with c=1, then enforce constraint by scaling? constraint not scale-free in this normalised form; sample t and solve
cnt = 0; worst = 1e9
for tt in rng.uniform(0.3, 6, 20000):
    s, p = 4*tt - 1, tt**3
    disc = s*s - 4*p
    if s <= 0 or disc < 0: continue
    a1 = (s + math.sqrt(disc))/2; b1 = (s - math.sqrt(disc))/2
    if b1 <= 0: continue
    for (a, b, c) in [(a1, b1, 1.0)]:
        lam = rng.uniform(0.1, 10)
        a, b, c = lam*a, lam*b, lam*c
        assert abs(a + b + c - 4*(a*b*c)**(1/3)) < 1e-8*lam
        v = 2*(a*b + b*c + c*a) + 4*min(a*a, b*b, c*c) - (a*a + b*b + c*c)
        worst = min(worst, v/lam**2); cnt += 1
true("O6 USAMO2018 on constraint surface", worst >= -1e-9, f"{cnt} samples, min={worst:.3e}")
e1, e2 = (7 + math.sqrt(17))/2, (7 - math.sqrt(17))/2
close("O6 equality constraint", e1 + e2 + 1, 4*(e1*e2)**(1/3))
close("O6 equality value", 2*(e1*e2 + e1 + e2) + 4 - (e1*e1 + e2*e2 + 1), 0)
true("O6 c=1 is the minimum at equality", e2 > 1)
# O7 ISL 2022 A1: identity and a random search for sequences
ident("O7 rewrite", (B_**2 + A_*C_ - A_ - C_) - ((B_**2 - 1) - (1 - A_)*(C_ - 1)))
viol = 0
for _ in range(20000):
    a = rng.uniform(0.01, 3, 4)  # a_{m-1}, a_m, a_{m+1}, a_{m+2}
    if (a[2]**2 + a[1]*a[3] <= a[1] + a[3]) and (a[1]**2 + a[0]*a[2] <= a[0] + a[2]) and a[1] > 1 and a[2] > 1:
        viol += 1
true("O7 no consecutive pair >1 (random 4-windows)", viol == 0, f"{viol}")
close("O7 constant sequence", 1 + 1 - 2, 0)

finish()
