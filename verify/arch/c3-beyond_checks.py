import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section "Beyond the Triangle" (c3-beyond).
import itertools
M = 100_000
def chkv(name, v, tol=1e-9):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    true(name, v.min() >= -tol * max(1.0, np.abs(v).max() * 1e-7), f"min={v.min():.3e}")
def cross(o, p, q): return (p[..., 0]-o[..., 0])*(q[..., 1]-o[..., 1]) - (p[..., 1]-o[..., 1])*(q[..., 0]-o[..., 0])
def seg_cross(p1, p2, p3, p4):
    return (cross(p1, p2, p3)*cross(p1, p2, p4) < 0) & (cross(p3, p4, p1)*cross(p3, p4, p2) < 0)
# ---- T01: regular n-gon in unit circle: sum PA_i >= n (pairing for even n, projection for all n)
for n in [3, 4, 5, 6, 7, 8]:
    V = np.exp(2j*math.pi*np.arange(n)/n); P = np.concatenate([rng.uniform(-3, 3, M) + 1j*rng.uniform(-3, 3, M), 1e-3*np.exp(1j*rng.uniform(0, 7, 1000))])
    S = np.abs(P[:, None] - V[None, :]).sum(1); chkv(f"T01 n={n} sum >= n", S - n)
    true(f"T01 n={n} strict off centre", (S[-1000:] - n).min() > 0)
    true(f"T01 n={n} unit vectors sum 0", abs(V.sum()) < 1e-12)
# ---- T02: unit cube, sum of distances to 8 vertices >= 4 sqrt3
Vc = np.array(list(itertools.product([0, 1], repeat=3)), float); P = rng.uniform(-1, 2, (M, 3))
S = np.linalg.norm(P[:, None, :] - Vc[None], axis=2).sum(1); chkv("T02 cube", S - 4*math.sqrt(3))
close("T02 centre", np.linalg.norm(Vc - 0.5, axis=1).sum(), 4*math.sqrt(3))
# ---- T03: min of the four-root expression = 23 at the diagonal intersection (45/14, 30/7)
F = lambda x, y: np.hypot(x, y) + np.hypot(x-5, y) + np.hypot(x-6, y-8) + np.hypot(x, y-12)
X = reals(2, M, 15); chk("T03 >= 23", lambda x, y: F(x, y) - 23, X)
close("T03 value at intersection", F(45/14, 30/7), 23)
close("T03 AC", math.hypot(6, 8), 10); close("T03 BD", math.hypot(5, 12), 13)
true("T03 diagonals cross", bool(seg_cross(np.array([0., 0]), np.array([6., 8]), np.array([5., 0]), np.array([0., 12]))))
# ---- T04: red-blue min matching is non-crossing (brute force)
ok = True
for _ in range(300):
    n = 5; R = rng.uniform(0, 1, (n, 2)); B = rng.uniform(0, 1, (n, 2)); best = None
    for perm in itertools.permutations(range(n)):
        L = sum(np.linalg.norm(R[i] - B[perm[i]]) for i in range(n))
        if best is None or L < best[0]: best = (L, perm)
    perm = best[1]
    for i in range(n):
        for j in range(i+1, n):
            if seg_cross(R[i], B[perm[i]], R[j], B[perm[j]]): ok = False
true("T04 minimal red-blue matching non-crossing (300 trials, n=5)", ok)
# crossing segments: uncrossing strictly shortens
P4 = rng.uniform(0, 1, (M, 4, 2)); A_, B_, C_, D_ = P4[:, 0], P4[:, 1], P4[:, 2], P4[:, 3]
cr = seg_cross(A_, B_, C_, D_)
d = lambda u, v: np.linalg.norm(u - v, axis=-1)
chkv("T04 lemma AC+BD < AB+CD when AB,CD cross", (d(A_, B_) + d(C_, D_) - d(A_, D_) - d(C_, B_))[cr])
chkv("T04 lemma other reconnection", (d(A_, B_) + d(C_, D_) - d(A_, C_) - d(B_, D_))[cr])
# ---- T05: convex ABCD with AB+BD <= AC+CD => AB < AC
def rand_convex(n=M):
    th = np.sort(rng.uniform(0, 2*math.pi, (n, 4)), axis=1); rr = np.exp(rng.uniform(-1, 1, (n, 4)))
    Pz = rr*np.exp(1j*th); Q = np.stack([Pz.real, Pz.imag], -1)
    c = np.stack([cross(Q[:, i], Q[:, (i+1)%4], Q[:, (i+2)%4]) for i in range(4)], 1)
    return Q[(c > 0).all(1)]
Q = rand_convex(); A_, B_, C_, D_ = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
hyp = d(A_, B_) + d(B_, D_) <= d(A_, C_) + d(C_, D_)
true("T05 AB<AC under hypothesis", np.all(d(A_, B_)[hyp] < d(A_, C_)[hyp]), f"{hyp.sum()} cases")
chkv("T05 diagonals beat opposite sides", d(A_, C_) + d(B_, D_) - d(A_, B_) - d(C_, D_))
# ---- T06: shortest tour is simple (brute force n=7)
ok = True
for _ in range(100):
    n = 7; Pp = rng.uniform(0, 1, (n, 2)); best = None
    for perm in itertools.permutations(range(1, n)):
        tour = (0,) + perm; L = sum(np.linalg.norm(Pp[tour[i]] - Pp[tour[(i+1) % n]]) for i in range(n))
        if best is None or L < best[0]: best = (L, tour)
    t = best[1]
    for i in range(n):
        for j in range(i+2, n):
            if i == 0 and j == n-1: continue
            if seg_cross(Pp[t[i]], Pp[t[(i+1) % n]], Pp[t[j]], Pp[t[(j+1) % n]]): ok = False
true("T06 shortest tours simple (100 trials, n=7)", ok)
# ---- T07: hexagon side 1: vertices + centre have all distances >= 1; triangle diameter = 1
H = np.concatenate([np.exp(1j*math.pi/3*np.arange(6)), [0]])
dd = np.abs(H[:, None] - H[None, :]) + np.eye(7)*9; close("T07 sharp configuration min distance", dd.min(), 1)
# random pairs inside an equilateral triangle of side 1 are <= 1 apart
def in_tri(N):
    u = rng.uniform(0, 1, (N, 2)); m = u.sum(1) > 1; u[m] = 1 - u[m]
    return u[:, 0]*1 + u[:, 1]*np.exp(1j*math.pi/3)
Z1, Z2 = in_tri(M), in_tri(M); chkv("T07 triangle diameter 1", 1 - np.abs(Z1 - Z2))
# ---- T08: cube side 1/2 has diagonal sqrt3/2
close("T08", math.sqrt(3)*0.5, math.sqrt(3)/2)
# ---- T09: triangle in square of side 1/2 has area <= 1/8
Pq = rng.uniform(0, 0.5, (M, 3, 2)); ar = 0.5*np.abs(cross(Pq[:, 0], Pq[:, 1], Pq[:, 2])); chkv("T09 area <= 1/8", 1/8 - ar)
close("T09 9 points, 4 squares -> 3 in one", math.ceil(9/4), 3)
# ---- T10: 51 points, 25 squares of side 1/5, circumradius sqrt2/10 < 1/7
true("T10 sqrt2/10 < 1/7", math.sqrt(2)/10 < 1/7, f"{math.sqrt(2)/10:.5f} < {1/7:.5f}"); close("T10 ceil(51/25)", math.ceil(51/25), 3)
# ---- T11: box with surface S: V <= (S/6)^{3/2}, d^2 >= S/2
X = pos3(); a, b, c = X.T; S = 2*(a*b + b*c + c*a)
chkv("T11 volume", (S/6)**1.5 - a*b*c); chkv("T11 diagonal", a*a + b*b + c*c - S/2)
close("T11 cube", (6/6)**1.5, 1)
# ---- T12: trirectangular tetrahedron: S_ABC = 1/2 sqrt(a^2b^2+b^2c^2+c^2a^2) >= sqrt3/2 (6V)^{2/3}
av, bv, cv = sp.symbols('a b c', positive=True)
Avec = sp.Matrix([av, 0, 0]); Bvec = sp.Matrix([0, bv, 0]); Cvec = sp.Matrix([0, 0, cv])
cr3 = (Bvec - Avec).cross(Cvec - Avec)
ident("T12 De Gua", cr3.dot(cr3) - (av**2*bv**2 + bv**2*cv**2 + cv**2*av**2))
SA = 0.5*np.sqrt(a*a*b*b + b*b*c*c + c*c*a*a); chkv("T12", SA - math.sqrt(3)/2*(a*b*c)**(2/3))
close("T12 equality a=b=c=1", 0.5*math.sqrt(3), math.sqrt(3)/2)
# ---- T13: a+b+c=5, ab+bc+ca=7: 49/27 <= abc <= 3
g = lambda t: t**3 - 5*t**2 + 7*t
close("T13 g(1)", g(1), 3); close("T13 g(7/3)", g(7/3), 49/27)
close("T13 (1,1,3) sums", 1 + 1 + 3, 5); close("T13 (1,1,3) pair sum", 1 + 3 + 3, 7)
close("T13 (7/3,7/3,1/3)", 7/3*7/3 + 2*7/3*1/3, 7); close("T13 (7/3,7/3,1/3) volume", 49/27, (7/3)**2/3)
# sample: points on the curve a+b+c=5, ab+bc+ca=7 (circle), check abc in range
phi = rng.uniform(0, 2*math.pi, M); rad = math.sqrt(25 - 14 - 25/3)  # |v|^2 = (a^2+b^2+c^2) - 25/3
e1 = np.array([1, -1, 0])/math.sqrt(2); e2 = np.array([1, 1, -2])/math.sqrt(6)
Pts = 5/3 + rad*(np.cos(phi)[:, None]*e1 + np.sin(phi)[:, None]*e2)
true("T13 curve check", np.allclose(Pts.sum(1), 5) and np.allclose(Pts[:, 0]*Pts[:, 1] + Pts[:, 1]*Pts[:, 2] + Pts[:, 2]*Pts[:, 0], 7))
true("T13 all on curve positive", Pts.min() > 0)
r_ = Pts.prod(1); true("T13 range", r_.min() >= 49/27 - 1e-9 and r_.max() <= 3 + 1e-9, f"[{r_.min():.6f},{r_.max():.6f}]")
close("T13 range attained min", r_.min(), 49/27, 1e-6); close("T13 range attained max", r_.max(), 3, 1e-6)
# ---- T14 (decoy): regular tetrahedron edge 1: sum PA >= sqrt6, pairing gives only 2
Vt = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)/(2*math.sqrt(2))  # edge 1
close("T14 edge", np.linalg.norm(Vt[0] - Vt[1]), 1)
P = np.concatenate([rng.uniform(-1, 1, (M, 3)), 1e-3*rng.standard_normal((1000, 3))])
S = np.linalg.norm(P[:, None] - Vt[None], axis=2).sum(1); chkv("T14 >= sqrt6", S - math.sqrt(6))
close("T14 centre", np.linalg.norm(Vt, axis=1).sum(), math.sqrt(6))
true("T14 sqrt6 > 2 (pairing not sharp)", math.sqrt(6) > 2)
# opposite edges AB, CD are skew: distance between their lines > 0
close("T14 distance between opposite edges = 1/sqrt2", np.linalg.norm((Vt[0] + Vt[1])/2 - (Vt[2] + Vt[3])/2), 1/math.sqrt(2))
# ---- T15 (decoy): max matching need not be crossing; true in convex position
Ap, Bp, Cp, Dp = np.array([-10., 0]), np.array([10., 0]), np.array([0., 1]), np.array([0., 0.5])
m1 = d(Ap, Bp) + d(Cp, Dp); m2 = d(Ap, Cp) + d(Bp, Dp); m3 = d(Ap, Dp) + d(Bp, Cp)
true("T15 counterexample: AB+CD is max", m1 > m2 and m1 > m3, f"{m1:.4f} > {m2:.4f}, {m3:.4f}")
true("T15 AB, CD disjoint", not seg_cross(Ap, Bp, Cp, Dp))
close("T15 m2 value", m2, math.sqrt(101) + math.sqrt(100.25))
ok = True
for _ in range(300):
    n = 4; th = np.sort(rng.uniform(0, 2*math.pi, 2*n)); rr = 1 + 0.3*rng.uniform(-1, 1, 2*n)
    Pp = np.stack([rr*np.cos(th), rr*np.sin(th)], 1)
    hull_ok = all(cross(Pp[i], Pp[(i+1) % (2*n)], Pp[(i+2) % (2*n)]) > 0 for i in range(2*n))
    if not hull_ok: continue
    best = None
    def matchings(lst):
        if not lst: yield []; return
        a0 = lst[0]
        for k in range(1, len(lst)):
            for rest in matchings(lst[1:k] + lst[k+1:]): yield [(a0, lst[k])] + rest
    for mt in matchings(list(range(2*n))):
        L = sum(np.linalg.norm(Pp[i] - Pp[j]) for i, j in mt)
        if best is None or L > best[0]: best = (L, mt)
    mt = best[1]
    for (i, j), (k, l) in itertools.combinations(mt, 2):
        if not seg_cross(Pp[i], Pp[j], Pp[k], Pp[l]): ok = False
true("T15 convex position: max matching pairwise crossing", ok)
# ---- T16: quadrilateral of diameter 1: area <= 1/2; kite with perpendicular unit diagonals
Kq = np.array([[-0.3, 0], [0, -0.5], [0.7, 0], [0, 0.5]])
dm = max(np.linalg.norm(Kq[i] - Kq[j]) for i in range(4) for j in range(4)); close("T16 kite diameter 1", dm, 1)
close("T16 kite area 1/2", 0.5*abs(sum(cross(np.zeros(2), Kq[i], Kq[(i+1) % 4]) for i in range(4))), 0.5)
Q = rand_convex(); dmx = np.max(np.stack([d(Q[:, i], Q[:, j]) for i in range(4) for j in range(i+1, 4)], 1), 1)
K = 0.5*np.abs(sum(cross(np.zeros((len(Q), 2)), Q[:, i], Q[:, (i+1) % 4]) for i in range(4)))
chkv("T16 area <= diam^2/2", dmx**2/2 - K)
# ---- T17: equilateral triangle side 1 cut into 4 of side 1/2; 5 points -> two within 1/2
Z1, Z2 = in_tri(M)/2, in_tri(M)/2; chkv("T17 small triangle diameter 1/2", 0.5 - np.abs(Z1 - Z2))
W5 = np.array([0, 1, np.exp(1j*math.pi/3), 0.5, np.exp(1j*math.pi/3)/2])
close("T17 sharp: vertices and two midpoints, min distance 1/2", (np.abs(W5[:, None] - W5[None, :]) + 9*np.eye(5)).min(), 0.5)
# ---- T18: trirectangular tetrahedron, total edge L: V <= L^3/(162(1+sqrt2)^3)
L = a + b + c + np.hypot(a, b) + np.hypot(b, c) + np.hypot(c, a)
chkv("T18", L**3/(162*(1 + math.sqrt(2))**3) - a*b*c/6)
close("T18 equality a=b=c=1", (3 + 3*math.sqrt(2))**3/(162*(1 + math.sqrt(2))**3), 1/6)
# ---- T19: convex hexagon: sum PA >= AD+BE+CF
def rand_convex_n(n, N):
    th = np.sort(rng.uniform(0, 2*math.pi, (N, n)), axis=1); rr = np.exp(rng.uniform(-0.7, 0.7, (N, n)))
    Q = np.stack([rr*np.cos(th), rr*np.sin(th)], -1)
    c = np.stack([cross(Q[:, i], Q[:, (i+1) % n], Q[:, (i+2) % n]) for i in range(n)], 1)
    return Q[(c > 0).all(1)]
Q6 = rand_convex_n(6, M); P = rng.uniform(-3, 3, (len(Q6), 2))
S = sum(d(P, Q6[:, i]) for i in range(6)); Dg = d(Q6[:, 0], Q6[:, 3]) + d(Q6[:, 1], Q6[:, 4]) + d(Q6[:, 2], Q6[:, 5])
chkv("T19 hexagon", S - Dg)
Vc9 = np.vstack([Vc, [0.5, 0.5, 0.5]]); D9 = np.linalg.norm(Vc9[:, None] - Vc9[None], axis=2) + 9*np.eye(9)
close("T08 sharp: cube vertices + centre min distance", D9.min(), math.sqrt(3)/2)
close("T03 X on AC", 6*15/28, 45/14); close("T03 X on BD", 5 - 5*5/14, 45/14); close("T03 X y", 12*5/14, 30/7)
close("T15 AB+CD", m1, 20.5)
P4c = [Ap, Bp, Cp, Dp]; true("T15 no three collinear", all(abs(cross(P4c[i], P4c[j], P4c[k])) > 1e-9 for i, j, k in itertools.combinations(range(4), 3)))
true("T13 cube impossible", abs(3*(5/3)**2 - 7) > 1e-3)
ident("T12 cross product", ((Bvec - Avec).cross(Cvec - Avec) - sp.Matrix([bv*cv, cv*av, av*bv])).norm())
# ==== Olympiad problems ====
# o1 (Vietnam 1997): max triangle area with vertices in a cube = sqrt3/2 (unit), at vertices; convexity sampled
Vc = [np.array(v, float) for v in itertools.product((0, 1), repeat=3)]
mt = max(np.linalg.norm(np.cross(q - p, r - p))/2 for p, q, r in itertools.combinations(Vc, 3))
close("o1 largest vertex triangle in unit cube", mt, math.sqrt(3)/2)
P3 = rng.uniform(0, 1, (200000, 3, 3)); ar = np.linalg.norm(np.cross(P3[:, 1] - P3[:, 0], P3[:, 2] - P3[:, 0]), axis=1)/2
true("o1 sampled triangles in cube <= sqrt3/2", ar.max() <= math.sqrt(3)/2 + 1e-12, f"max {ar.max():.4f}")
true("o1 sqrt3/18 < 7/72 and 75 > 2*27", math.sqrt(3)/18 < 7/72 and 75 > 2*27)
areas = sorted({round(float(np.linalg.norm(np.cross(q - p, r - p))/2), 9) for p, q, r in itertools.combinations(Vc, 3)} - {0.0})
true("o1 vertex triangle areas are 1/2, sqrt2/2, sqrt3/2", np.allclose(areas, [0.5, math.sqrt(2)/2, math.sqrt(3)/2]), str(areas))
# o2 (ISL 1995 G6): random tetrahedra
ok1 = ok2 = okpow = True; cnt = 0
for _ in range(20000):
    X = rng.normal(size=(4, 3))
    if abs(np.linalg.det(X[1:] - X[0])) < 1e-2: continue
    Mx = 2*(X[1:] - X[0]); rhs = (X[1:]**2).sum(1) - (X[0]**2).sum()
    O = np.linalg.solve(Mx, rhs); R2 = ((X[0] - O)**2).sum(); G = X.mean(0)
    GA = np.linalg.norm(X - G, axis=1)
    # second intersection of line from vertex through G with the sphere
    Ap = []
    for V in X:
        u = (G - V)/np.linalg.norm(G - V); t = -2*np.dot(V - O, u); Ap.append(V + t*u)
    GAp = np.linalg.norm(np.array(Ap) - G, axis=1); rho = R2 - ((G - O)**2).sum()
    okpow &= np.allclose(GA*GAp, rho) and abs((GA**2).sum() - 4*rho) < 1e-8*max(1, rho)
    ok1 &= np.prod(GA) <= np.prod(GAp)*(1 + 1e-12); ok2 &= (1/GAp).sum() <= (1/GA).sum()*(1 + 1e-12); cnt += 1
true("o2 power and sum of squares", okpow); true("o2 product inequality", ok1, f"{cnt} tetrahedra"); true("o2 reciprocal inequality", ok2)
X = pos(4, M); chkv("o2 (sum x^2)(sum 1/x) >= 4 sum x", (X**2).sum(1)*(1/X).sum(1) - 4*X.sum(1))
Xr = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float); G = Xr.mean(0)
close("o2 regular tetrahedron: G = O", np.linalg.norm(G), 0)
# o3 (ISL 1996 G9): random polygons (not necessarily convex) and points
okp = True; okpair = True
for _ in range(3000):
    n = rng.integers(3, 9); V = rng.normal(size=(n, 2))*rng.uniform(0.2, 3); O = rng.normal(size=2)*2
    W = np.roll(V, -1, 0); a = np.linalg.norm(W - V, axis=1); dv = np.linalg.norm(V - O, axis=1); dw = np.roll(dv, -1)
    h = np.abs((W - V)[:, 0]*(O - V)[:, 1] - (W - V)[:, 1]*(O - V)[:, 0])/a
    okpair &= np.all(dv + dw >= np.sqrt(a**2 + 4*h**2) - 1e-9)
    okp &= dv.sum()**2 - h.sum()**2 >= a.sum()**2/4 - 1e-9
true("o3 pair bound d_i+d_{i+1} >= sqrt(a^2+4h^2)", okpair); true("o3 d^2 - h^2 >= p^2/4", okp)
n = 7; V = np.column_stack([np.cos(2*np.pi*np.arange(n)/n), np.sin(2*np.pi*np.arange(n)/n)]); W = np.roll(V, -1, 0)
a = np.linalg.norm(W - V, axis=1); h = np.abs((W[:, 0]*V[:, 1] - W[:, 1]*V[:, 0]))/a
close("o3 equality for regular polygon about centre", n**2 - h.sum()**2, a.sum()**2/4)
finish()
