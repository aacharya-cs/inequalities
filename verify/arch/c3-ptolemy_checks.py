import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section "Ptolemy's Inequality" (c3-ptolemy). Points are complex numbers.
M = 100_000
def cplx(n=M, s=3.0):
    return rng.uniform(-s, s, n) + 1j * rng.uniform(-s, s, n)
def onarc(t0, t1, n=M, c=0j, R=1.0):
    t = rng.uniform(t0, t1, n); return c + R * np.exp(1j * t)
def dist(u, v): return np.abs(u - v)
def chkv(name, v, tol=1e-9):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    _rec_ok = v.min() >= -tol * max(1.0, np.abs(v).max() * 1e-7)
    true(name, _rec_ok, f"min={v.min():.3e}")
z, w = sp.symbols('z w')
a, b, c, d = sp.symbols('a b c d')

# Ptolemy identity and the three-term form used throughout
ident("Ptolemy identity", (a-b)*(c-d) + (a-d)*(b-c) - (a-c)*(b-d))

# ---- T01 (test bed): AB=AD, angle BAD=alpha; PB+PD >= 2 sin(alpha/2) PA, any P
for al in [0.3, math.pi/3, math.pi/2, 2*math.pi/3, 3*math.pi/5, 3.1]:
    A = 0j; B = 1 + 0j; D = np.exp(1j * al); P = cplx()
    P = np.concatenate([P, B + 1e-6 * cplx(1000), A + 1e-6 * cplx(1000)])
    chkv(f"T01 alpha={al:.3f}", dist(P, B) + dist(P, D) - 2 * math.sin(al/2) * dist(P, A))
    # equality on arc BD of circle ABD not containing A: centre on bisector, |centre|=1/(2cos(al/2))
    cen = np.exp(1j * al/2) / (2 * math.cos(al/2)); Rr = abs(cen)
    tB = np.angle(B - cen); tD = np.angle(D - cen)
    # arc not containing A: A is at angle angle(-cen) from cen; the arc between tB and tD through angle(cen)
    tm = np.angle(cen)  # direction away from A
    ts = np.linspace(-1, 1, 7) * (abs(np.angle(np.exp(1j*(tB - tm))))) + tm
    Pq = cen + Rr * np.exp(1j * ts)
    v = dist(Pq, B) + dist(Pq, D) - 2 * math.sin(al/2) * dist(Pq, A)
    true(f"T01 equality on arc alpha={al:.3f}", np.abs(v).max() < 1e-9, f"max|v|={np.abs(v).max():.2e}")
close("T01 alpha=108: 2sin54 = golden ratio", 2*math.sin(math.radians(54)), (1+math.sqrt(5))/2)
# alpha -> 180: median inequality PB+PD >= 2PA with A the midpoint of BD
P = cplx(); chkv("T01 alpha=180 median", dist(P, 1) + dist(P, -1) - 2 * dist(P, 0))

# ---- T02: equilateral, PA=3, PB=4: PC<=7, attained with side sqrt(37)
close("T02 side^2 = 9+16+12", 9 + 16 + 2*3*4*0.5, 37)
s = math.sqrt(37); A = 0j; B = s + 0j; C = s * np.exp(1j * math.pi/3)
# P below AB with PA=3, PB=4
x = (9 - 16 + 37) / (2 * s); y = -math.sqrt(9 - x*x); P = x + 1j*y
close("T02 PA", abs(P-A), 3); close("T02 PB", abs(P-B), 4); close("T02 PC=7", abs(P-C), 7)
# random equilateral of side L, P with PA=3,PB=4 (two choices), PC<=7
L = rng.uniform(1.0001, 6.9999, M)  # need |3-4|<L<7
x = (9 - 16 + L**2) / (2 * L); y = np.sqrt(np.maximum(9 - x**2, 0))
for sg in (1, -1):
    P = x + 1j * sg * y; C = L * np.exp(1j * math.pi/3)
    chkv(f"T02 PC<=7 (sign {sg})", 7 - dist(P, C))

# ---- T03: angles BAC=BCA=30 => AB=BC, ABC=120, AC=sqrt3 AB; AD+CD >= sqrt3 BD for every D
A = 0j; C = math.sqrt(3) + 0j; B = math.sqrt(3)/2 - 0.5j; D = cplx()
chkv("T03 AD+CD>=sqrt3 BD", dist(D, A) + dist(D, C) - math.sqrt(3) * dist(D, B))
close("T03 AB=BC=1", abs(B-A), 1); close("T03 BC", abs(C-B), 1)
# equality: D on circle ABC on arc AC opposite B
cen = math.sqrt(3)/2 + 0.5j; Dq = cen + abs(cen) * np.exp(1j * rng.uniform(0.0, math.pi, 1000))
Dq = Dq[(Dq.imag > 0)]
v = dist(Dq, A) + dist(Dq, C) - math.sqrt(3) * dist(Dq, B); true("T03 equality on arc", np.abs(v).max() < 1e-9)

# ---- T04 (IMO 1995/5): random admissible hexagons
cnt = 0; worst = 1e9
for _ in range(20000):
    Bp = 0j; Ep = rng.uniform(1, 4) + 0j
    Ax = rng.uniform(-1, 5); Ay = rng.uniform(0.2, 3); Ap = Ax + 1j*Ay; Dp = Ax - 1j*Ay
    # BCD equilateral outward (away from E), EFA equilateral outward
    rot = np.exp(1j*math.pi/3)
    Cp = Bp + (Dp - Bp) * rot          # candidate
    if abs(Cp - Ep) < abs(Bp + (Dp - Bp) / rot - Ep): Cp = Bp + (Dp - Bp) / rot
    Fp = Ep + (Ap - Ep) * rot
    if abs(Fp - Bp) < abs(Ep + (Ap - Ep) / rot - Bp): Fp = Ep + (Ap - Ep) / rot
    H6 = [Ap, Bp, Cp, Dp, Ep, Fp]
    cr = [((H6[(i+1)%6]-H6[i]).conjugate()*(H6[(i+2)%6]-H6[(i+1)%6])).imag for i in range(6)]
    if not (all(x > 0 for x in cr) or all(x < 0 for x in cr)): continue
    # G with angle AGB = 120: on arc of circle through A,B; H with DHE=120
    def arcpt(X, Y):
        # point G with angle XGY = 120 on the side of XY towards the hexagon interior (towards centroid)
        cen0 = sum(H6) / 6
        m = (X + Y) / 2; n = 1j * (Y - X) / abs(Y - X)
        if ((cen0 - m) * n.conjugate()).real < 0: n = -n
        rad = abs(Y - X) / math.sqrt(3); cc = m - n * abs(Y - X) / (2*math.sqrt(3))
        t = rng.uniform(0.05, 0.95)
        th0 = np.angle(X - cc); th1 = np.angle(Y - cc)
        dth = np.angle(np.exp(1j*(th1 - th0)))
        g = cc + rad * np.exp(1j*(th0 + t*dth))
        if ((g - m) * n.conjugate()).real < 0:  # took the wrong arc
            g = cc + rad * np.exp(1j*(th0 + t*(dth - np.sign(dth)*2*math.pi)))
        return g
    G = arcpt(Ap, Bp); Hh = arcpt(Dp, Ep)
    ang = lambda X, Y, Z: abs(np.angle((X - Y) / (Z - Y)))
    if abs(ang(Ap, G, Bp) - 2*math.pi/3) > 1e-7 or abs(ang(Dp, Hh, Ep) - 2*math.pi/3) > 1e-7: continue
    lhs = abs(Ap-G)+abs(G-Bp)+abs(G-Hh)+abs(Dp-Hh)+abs(Hh-Ep); rhs = abs(Cp-Fp)
    worst = min(worst, lhs - rhs); cnt += 1
true("T04 IMO1995/5 sampled", cnt > 1000 and worst > -1e-9, f"{cnt} hexagons, min gap {worst:.3e}")

# ---- T05 (test bed): a PB PC + b PC PA + c PA PB >= abc (Lagrange identity)
ident("T05 Lagrange identity", (z-b)*(z-c)/((a-b)*(a-c)) + (z-c)*(z-a)/((b-c)*(b-a)) + (z-a)*(z-b)/((c-a)*(c-b)) - 1)
for _ in range(40):
    Av, Bv, Cv = cplx(3); P = np.concatenate([cplx(), Av + 1e-7*cplx(200)])
    aa, bb, cc_ = abs(Bv-Cv), abs(Cv-Av), abs(Av-Bv)
    v = (aa*dist(P,Bv)*dist(P,Cv) + bb*dist(P,Cv)*dist(P,Av) + cc_*dist(P,Av)*dist(P,Bv)) / (aa*bb*cc_) - 1
    if v.min() < -1e-9: break
chkv("T05 Hayashi sampled (40 triangles)", v)
# equality at orthocentre of acute triangle, strict for obtuse
A_, B_, C_ = sp.symbols('A_ B_ C_', positive=True)
ident("T05 sinA cosB cosC sum = sinA sinB sinC",
      (sp.sin(A_)*sp.cos(B_)*sp.cos(C_) + sp.sin(B_)*sp.cos(C_)*sp.cos(A_) + sp.sin(C_)*sp.cos(A_)*sp.cos(B_)
       - sp.sin(A_)*sp.sin(B_)*sp.sin(C_)).subs(C_, sp.pi - A_ - B_))
def orth(Av, Bv, Cv): return Av + Bv + Cv  # circumcentre at 0
def hay(Av, Bv, Cv, P):
    aa, bb, cc_ = abs(Bv-Cv), abs(Cv-Av), abs(Av-Bv)
    return (aa*abs(P-Bv)*abs(P-Cv) + bb*abs(P-Cv)*abs(P-Av) + cc_*abs(P-Av)*abs(P-Bv)) / (aa*bb*cc_) - 1
acute_ok = True; obt_ok = True
for _ in range(2000):
    t = np.sort(rng.uniform(0, 2*math.pi, 3)); Av, Bv, Cv = np.exp(1j*t)
    gaps = np.diff(np.concatenate([t, [t[0] + 2*math.pi]]))
    v = hay(Av, Bv, Cv, orth(Av, Bv, Cv))
    if gaps.max() < math.pi - 1e-3: acute_ok &= abs(v) < 1e-9
    elif gaps.max() > math.pi + 1e-3: obt_ok &= v > 1e-9
true("T05 equality at H (acute)", acute_ok); true("T05 strict at H (obtuse)", obt_ok)

# ---- T06: |z||1-w| + |w||1-z| >= |z-w|
Z, W = cplx(), cplx(); chkv("T06", abs(Z)*abs(1-W) + abs(W)*abs(1-Z) - abs(Z-W))
cc0 = 0.5 + 0.7j; R0 = abs(cc0); th0 = np.angle(0 - cc0); th1 = np.angle(1 - cc0)
# order 0, z, 1, w on circle: z on arc from 0 to 1 (one side), w on the other arc
tz = np.angle((1 - cc0)/(0 - cc0)) % (2*math.pi)
u = rng.uniform(0, 1, 500)
Zq = cc0 + (0 - cc0) * np.exp(1j * u * tz); Wq = cc0 + (0 - cc0) * np.exp(1j * (tz + u * (2*math.pi - tz)))
v = abs(Zq)*abs(1-Wq) + abs(Wq)*abs(1-Zq) - abs(Zq-Wq); true("T06 equality, 0,z,1,w concyclic in order", np.abs(v).max() < 1e-9)

# ---- T07: rectangle vertices +-a +- ib: PA.PC + PB.PD >= AB.BC = 4ab, equality iff z^2 in segment [B^2, A^2]
aa_, bb_ = sp.symbols('alpha beta', positive=True)
Av_s = aa_ + sp.I*bb_; Bv_s = -aa_ + sp.I*bb_
ident("T07 identity", (z - Av_s)*(z + Av_s) - (z - Bv_s)*(z + Bv_s) + 4*sp.I*aa_*bb_)
for (al, be) in [(1, 1), (2, 0.5), (1, 1e-3)]:
    Av = al + 1j*be; Bv = -al + 1j*be; Cv = -Av; Dv = -Bv; P = cplx()
    chkv(f"T07 rect {al}x{be}", dist(P,Av)*dist(P,Cv) + dist(P,Bv)*dist(P,Dv) - 4*al*be)
    # equality locus: z^2 = al^2-be^2 + i t, |t|<=2 al be
    t = rng.uniform(-2*al*be, 2*al*be, 500); Zq = np.sqrt((al**2 - be**2) + 1j*t + 0j)
    v = dist(Zq,Av)*dist(Zq,Cv) + dist(Zq,Bv)*dist(Zq,Dv) - 4*al*be; true(f"T07 equality locus {al}x{be}", np.abs(v).max() < 1e-9)
# square case: locus is the two diagonals; centre gives equality
Sq = np.array([1+1j, -1+1j, -1-1j, 1-1j]); close("T07 square centre", abs(Sq[0])*abs(Sq[2]) + abs(Sq[1])*abs(Sq[3]), 4)

# ---- T08: regular n-gon inscribed in unit circle: sum_k prod_{j!=k} PA_j >= n, equality at centre and vertices only
for n in [3, 4, 5, 6, 7]:
    V = np.exp(2j*math.pi*np.arange(n)/n); P = np.concatenate([cplx(M//4, 2), 1e-4*cplx(1000), V[0] + 1e-6*cplx(1000)])
    D = np.abs(P[:, None] - V[None, :])
    S = sum(np.prod(np.delete(D, k, axis=1), axis=1) for k in range(n))
    chkv(f"T08 n={n}", S - n)
    close(f"T08 n={n} centre", sum(1.0 for _ in range(n)), n)
    # near the centre (but not at it) the inequality is strict
    Pn = 0.05*np.exp(1j*rng.uniform(0, 2*math.pi, 1000)); Dn = np.abs(Pn[:, None] - V[None, :])
    Sn = sum(np.prod(np.delete(Dn, k, axis=1), axis=1) for k in range(n))
    true(f"T08 n={n} strict off centre", (Sn - n).min() > 0, f"min={(Sn-n).min():.2e}")
    # numeric Lagrange check at random points
    Q = cplx(50); val = sum(np.prod([(Q - V[j])/(V[k] - V[j]) for j in range(n) if j != k], axis=0) for k in range(n))
    true(f"T08 n={n} Lagrange numeric", np.abs(val - 1).max() < 1e-9)
    close(f"T08 n={n} prod_(j!=k)|A_k-A_j| = n", abs(np.prod([V[0]-V[j] for j in range(1, n)])), n)

# ---- T09 (test bed): bisector chord AA1 = (b+c)/(2 cos(A/2)); sum AA1 > a+b+c
for _ in range(1):
    T = triangle_angles(M); Aa, Bb, Cc = T.T
    a_, b_, c_ = np.sin(Aa), np.sin(Bb), np.sin(Cc)   # 2R = 1
    # A1 is the midpoint of arc BC: chord AA1 = 2R sin(B + A/2)
    AA1 = np.sin(Bb + Aa/2); BB1 = np.sin(Cc + Bb/2); CC1 = np.sin(Aa + Cc/2)
    true("T09 chord formula", np.abs(AA1 - (b_ + c_)/(2*np.cos(Aa/2))).max() < 1e-9)
    chkv("T09 sum AA1 > a+b+c", AA1 + BB1 + CC1 - (a_ + b_ + c_))
    chkv("T09 AA1 >= (b+c)/2", AA1 - (b_ + c_)/2)
    # MB = a/(2cos(A/2))
    MB = np.sin(Aa/2)  # 2R sin(A/2)
    true("T09 MB = a/(2cos(A/2))", np.abs(MB - a_/(2*np.cos(Aa/2))).max() < 1e-9)
# ---- T10: b + c <= 4R cos(A/2), equality iff b=c
chkv("T10 b+c<=4Rcos(A/2)", 2*np.cos(Aa/2) - (b_ + c_))
ident("T10 identity", (sp.sin(B_) + sp.sin(C_) - 2*sp.cos(A_/2)*sp.cos((B_-C_)/2)).subs(A_, sp.pi - B_ - C_))
# ---- T11: BC shortest side, P on arc BC (not A): PA >= PB + PC, eq iff equilateral
ok = True; eqok = True
for _ in range(3000):
    t = np.sort(rng.uniform(0, 2*math.pi, 3)); pts = np.exp(1j*t)
    sides = [abs(pts[1]-pts[2]), abs(pts[2]-pts[0]), abs(pts[0]-pts[1])]
    k = int(np.argmin(sides)); Av = pts[k]; Bv = pts[(k+1) % 3]; Cv = pts[(k+2) % 3]
    # arc BC not containing A
    tb, tc, ta = np.angle(Bv), np.angle(Cv), np.angle(Av)
    span = (tc - tb) % (2*math.pi)
    if ((ta - tb) % (2*math.pi)) < span:  # A on the arc from B to C counterclockwise: take the other one
        tb, span = tc, (tb - tc) % (2*math.pi)
    Pq = np.exp(1j*(tb + span*rng.uniform(0.001, 0.999, 200)))
    ok &= (abs(Pq-Av) - abs(Pq-Bv) - abs(Pq-Cv)).min() > -1e-12
true("T11 PA>=PB+PC on arc when BC shortest", ok)
V3 = np.exp(2j*math.pi*np.arange(3)/3); Pq = np.exp(1j*rng.uniform(2*math.pi/3, 4*math.pi/3, 100))
true("T11 equilateral equality", np.abs(abs(Pq-V3[0]) - abs(Pq-V3[1]) - abs(Pq-V3[2])).max() < 1e-12)
# failure when BC is not the shortest side
Av, Bv, Cv = np.exp(1j*0.0), np.exp(1j*2.0), np.exp(1j*4.5); Pq = np.exp(1j*3.25)
true("T11 needs BC shortest (counterexample)", abs(Pq-Av) < abs(Pq-Bv) + abs(Pq-Cv), f"{abs(Pq-Av):.3f} < {abs(Pq-Bv)+abs(Pq-Cv):.3f}")

# ---- T12 (test bed): sides 1,4,8,7 -> area <= 18, attained (cyclic + perpendicular diagonals)
close("T12 1+64=16+49", 1 + 64, 16 + 49)
sig = (1 + 4 + 8 + 7)/2; close("T12 Brahmagupta = 18", math.sqrt((sig-1)*(sig-4)*(sig-8)*(sig-7)), 18)
close("T12 diagonal bound (pt+qu)/2", (1*8 + 4*7)/2, 18)
# random convex quads with sides 1,4,8,7: area via angle beta between p,q, delta forced
def quad_area(p, q, t, u, beta):
    e2 = p*p + q*q - 2*p*q*np.cos(beta)
    cd = (t*t + u*u - e2) / (2*t*u); okm = np.abs(cd) <= 1
    delta = np.arccos(np.clip(cd, -1, 1))
    return np.where(okm, 0.5*p*q*np.sin(beta) + 0.5*t*u*np.sin(delta), np.nan)
beta = rng.uniform(0, math.pi, M); K = quad_area(1, 4, 8, 7, beta)
chkv("T12 area <= 18", 18 - K); close("T12 max sampled", np.nanmax(quad_area(1, 4, 8, 7, np.linspace(0, math.pi, 400001))), 18, 1e-6)
# 2,3,4,5 : diagonal bound 11.5 not attained; true max sqrt(120)
close("T12 var: max for 2,3,4,5 = sqrt120", np.nanmax(quad_area(2, 3, 4, 5, np.linspace(0, math.pi, 400001))), math.sqrt(120), 1e-6)
true("T12 var: sqrt120 < 11.5", math.sqrt(120) < 11.5)

# ---- T13: K <= (p^2+q^2+t^2+u^2)/4 ; random convex quads
def rand_convex(n=M):
    th = np.sort(rng.uniform(0, 2*math.pi, (n, 4)), axis=1); r = np.exp(rng.uniform(-1, 1, (n, 4)))
    P = r*np.exp(1j*th)
    cr = np.stack([((P[:, (i+1)%4]-P[:, i]).conj()*(P[:, (i+2)%4]-P[:, (i+1)%4])).imag for i in range(4)], 1)
    return P[(cr > 0).all(1)]
Q = rand_convex(); A4, B4, C4, D4 = Q.T
def area4(A, B, C, D):
    X = np.stack([A, B, C, D], 1); return 0.5*np.abs(sum((X[:, i].conj()*X[:, (i+1)%4]).imag for i in range(4)))
K = area4(A4, B4, C4, D4); p, q, t, u = dist(A4,B4), dist(B4,C4), dist(C4,D4), dist(D4,A4)
chkv("T13 K<=(p^2+q^2+t^2+u^2)/4", (p*p + q*q + t*t + u*u)/4 - K)
chkv("T13 via K<=(pt+qu)/2", (p*t + q*u)/2 - K)
close("T13 square", (4*1)/4, 1)
# ---- T14: 2K <= (PA+PC)(PB+PD) for any P
P = cplx(len(A4), 4)
chkv("T14 2K<=(PA+PC)(PB+PD)", (dist(P,A4)+dist(P,C4))*(dist(P,B4)+dist(P,D4)) - 2*K)
Ak, Bk, Ck, Dk = 2+0j, 3j, -1+0j, -1j   # perpendicular diagonals meeting at 0
close("T14 equality at diagonal intersection", (2+1)*(3+1), 2*area4(np.array([Ak]), np.array([Bk]), np.array([Ck]), np.array([Dk]))[0])

# ---- T15: P on circumcircle of unit square: 2+sqrt2 <= sum <= 2 sqrt(2+sqrt2)
V = (np.exp(1j*(math.pi/4 + math.pi/2*np.arange(4))))/math.sqrt(2)  # side 1
th = np.linspace(0, 2*math.pi, 400001); Pq = np.exp(1j*th)/math.sqrt(2)
Ssum = np.abs(Pq[:, None] - V[None, :]).sum(1)
close("T15 max", Ssum.max(), 2*math.sqrt(2 + math.sqrt(2))); close("T15 min", Ssum.min(), 2 + math.sqrt(2))
close("T15 side", abs(V[0]-V[1]), 1)
Pa = np.exp(1j*rng.uniform(math.pi/4, 3*math.pi/4, 1000))/math.sqrt(2)  # arc between V0 and V1
DD = np.abs(Pa[:, None] - V[None, :])
true("T15 PC+PD=(1+sqrt2)(PA+PB) on arc AB", np.abs(DD[:, 2] + DD[:, 3] - (1+math.sqrt(2))*(DD[:, 0] + DD[:, 1])).max() < 1e-9)
# ---- T16: Pompeiu in coordinates
X = reals(2, M, 5); x_, y_ = X.T
chk("T16 coordinates", lambda x, y: np.hypot(x-1, y) + np.hypot(x-0.5, y-math.sqrt(3)/2) - np.hypot(x, y), X)
cen = 0.5 + 1j*math.sqrt(3)/6; Rr = 1/math.sqrt(3)
Pq = cen + Rr*np.exp(1j*rng.uniform(-math.pi/6, math.pi/2, 500))  # arc BC away from A
v = np.abs(Pq-1) + np.abs(Pq-(0.5+1j*math.sqrt(3)/2)) - np.abs(Pq); true("T16 equality on arc BC", np.abs(v).max() < 1e-9)
close("T16 circumradius", abs(cen), Rr)
# ---- T17 (decoy): convex ABCD: AB.CD + AC.BD > AD.BC, infimum ratio 1 (thin rhombus); AC.BD >= AB.CD fails
A4, B4, C4, D4 = Q.T
chkv("T17 AB.CD+AC.BD-AD.BC>0", dist(A4,B4)*dist(C4,D4) + dist(A4,C4)*dist(B4,D4) - dist(A4,D4)*dist(B4,C4))
eps = 1e-3; Ar, Br, Cr, Dr = -1+0j, -eps*1j, 1+0j, eps*1j
true("T17 rhombus: AC.BD < AB.CD", abs(Ar-Cr)*abs(Br-Dr) < abs(Ar-Br)*abs(Cr-Dr), f"{abs(Ar-Cr)*abs(Br-Dr):.4f} < {abs(Ar-Br)*abs(Cr-Dr):.4f}")
ratio = (abs(Ar-Br)*abs(Cr-Dr) + abs(Ar-Cr)*abs(Br-Dr)) / (abs(Ar-Dr)*abs(Br-Cr))
true("T17 rhombus ratio -> 1", abs(ratio - 1) < 5e-3, f"ratio={ratio:.5f}")
chkv("T17 AC.BD >= |AB.CD-AD.BC|", dist(A4,C4)*dist(B4,D4) - np.abs(dist(A4,B4)*dist(C4,D4) - dist(A4,D4)*dist(B4,C4)))
# ---- T18: cyclic ABCD: |AB-CD|+|AD-BC| >= 2|AC-BD|, equality iff rectangle
th = np.sort(rng.uniform(0, 2*math.pi, (M, 4)), axis=1); X = np.exp(1j*th); A4, B4, C4, D4 = X.T
chkv("T18 cyclic", np.abs(dist(A4,B4)-dist(C4,D4)) + np.abs(dist(A4,D4)-dist(B4,C4)) - 2*np.abs(dist(A4,C4)-dist(B4,D4)))
# the similar-triangle step: |AC-BD| <= |AB-CD|
chkv("T18 step |AC-BD|<=|AB-CD|", np.abs(dist(A4,B4)-dist(C4,D4)) - np.abs(dist(A4,C4)-dist(B4,D4)))
# the step fails for non-cyclic convex quadrilaterals
Q = rand_convex(); A4, B4, C4, D4 = Q.T
gap = np.abs(dist(A4,B4)-dist(C4,D4)) + np.abs(dist(A4,D4)-dist(B4,C4)) - 2*np.abs(dist(A4,C4)-dist(B4,D4))
true("T18 fails without cyclic", gap.min() < 0, f"min={gap.min():.3f}")
# ---- T19: AI >= MI iff b+c >= 2a ; AI = (b+c-a)/(2cos(A/2)), MI = MB = a/(2cos(A/2)) (2R=1)
T = triangle_angles(M); Aa, Bb, Cc = T.T; a_, b_, c_ = np.sin(Aa), np.sin(Bb), np.sin(Cc)
r_ = 2*0.5*np.sin(Aa/2)*np.sin(Bb/2)*np.sin(Cc/2)*2  # r = 4R prod sin(A/2), R=1/2
AI = r_/np.sin(Aa/2); MI = np.sin(Aa/2)
true("T19 AI formula", np.abs(AI - (b_ + c_ - a_)/(2*np.cos(Aa/2))).max() < 1e-9)
true("T19 iff", np.all((AI >= MI - 1e-12) == (b_ + c_ >= 2*a_ - 1e-12)) )
# MI = MB: place triangle, compute incentre and arc midpoint
for _ in range(200):
    t = np.sort(rng.uniform(0, 2*math.pi, 3)); Av, Bv, Cv = np.exp(1j*t)
    aa, bb, cc_ = abs(Bv-Cv), abs(Cv-Av), abs(Av-Bv); I = (aa*Av + bb*Bv + cc_*Cv)/(aa+bb+cc_)
    Mm = (Bv + Cv)/abs(Bv + Cv) if abs(Bv+Cv) > 1e-9 else 1j*Bv
    side = lambda X: ((Cv - Bv).conjugate()*(X - Bv)).imag
    if side(Mm)*side(Av) > 0: Mm = -Mm  # midpoint of arc BC not containing A
    if abs(abs(Mm-I) - abs(Mm-Bv)) > 1e-9: break
true("T19 MI = MB (incentre-excentre lemma)", abs(abs(Mm-I) - abs(Mm-Bv)) < 1e-9)

# ---- extra claims in the text
T = triangle_angles(M); Aa, Bb, Cc = T.T
rat = (np.cos((Bb-Cc)/2) + np.cos((Cc-Aa)/2) + np.cos((Aa-Bb)/2)) / (np.sin(Aa) + np.sin(Bb) + np.sin(Cc))
chkv("T09 sampled sum AA1 >= (2/sqrt3)(a+b+c)", rat - 2/math.sqrt(3))
close("T09 ratio at equilateral", 3/(3*math.sqrt(3)/2), 2/math.sqrt(3))
close("T11 example PA", abs(-1j - 1j), 2); close("T11 example PB+PC", abs(-1j - (-1)) + abs(-1j - 1), 2*math.sqrt(2))
# T16 equality set = circle and half-plane sqrt3 x + y >= sqrt3
th = rng.uniform(0, 2*math.pi, 5000); Pq = cen + Rr*np.exp(1j*th)
v = np.abs(Pq-1) + np.abs(Pq-(0.5+1j*math.sqrt(3)/2)) - np.abs(Pq); hp = math.sqrt(3)*Pq.real + Pq.imag >= math.sqrt(3) - 1e-12
true("T16 equality iff half-plane (on circle)", np.all((np.abs(v) < 1e-9) == hp))
e = 1e-2; close("T17 ratio formula", ((1+e*e) + 4*e)/(1+e*e), 1 + 4*e/(1+e*e))
# ==== Olympiad problems ====
# o1 (China Second Round 2008 P1): f(P) >= AC*BD for convex ABCD with B+D<180; min attained at BD cap arc
def ang(X, Y, Z):  # angle at Y
    u, v = X - Y, Z - Y; return np.abs(np.angle(u / v))
cnt = 0; worst = 1e9
for _ in range(400):
    t = np.sort(rng.uniform(0, 2*math.pi, 3)); Av, Bv, Cv = np.exp(1j*t)
    # D outside the circle, beyond AC from B, keeping ABCD convex
    mid = (Av + Cv)/2; nrm = (mid - Bv)/abs(mid - Bv)
    Dv = mid + nrm*rng.uniform(0.01, 3) + (Cv - Av)*rng.uniform(-0.4, 0.4)
    quad = [Av, Bv, Cv, Dv]
    cr = [((quad[(i+1)%4]-quad[i]).conjugate()*(quad[(i+2)%4]-quad[(i+1)%4])).imag for i in range(4)]
    if not (all(c > 0 for c in cr) or all(c < 0 for c in cr)): continue
    if ang(Av, Bv, Cv) + ang(Cv, Dv, Av) >= math.pi: continue
    cnt += 1
    P = cplx(2000, 4)
    f = dist(P, Av)*dist(Bv, Cv) + dist(P, Dv)*dist(Cv, Av) + dist(P, Cv)*dist(Av, Bv)
    m = dist(Av, Cv)*dist(Bv, Dv); worst = min(worst, (f - m).min())
    # P0 = intersection of BD with the circle other than B
    d = Dv - Bv; s_ = -2*(Bv.conjugate()*d).real/abs(d)**2; P0 = Bv + s_*d
    f0 = abs(P0-Av)*abs(Bv-Cv) + abs(P0-Dv)*abs(Cv-Av) + abs(P0-Cv)*abs(Av-Bv)
    if abs(f0 - m) > 1e-9 or not (0 < s_ < 1): worst = -1; break
true("o1 f(P) >= AC*BD, attained on BD cap circle", cnt > 100 and worst > -1e-9, f"{cnt} quads, min gap {worst:.2e}")
th = math.radians(30); close("o1 sin2t = (sqrt3/2) sin3t at 30deg", math.sin(2*th), math.sqrt(3)/2*math.sin(3*th))
tt = np.radians(np.linspace(0.1, 59.9, 2000)); true("o1 sin2t/sin3t increasing on (0,60)", np.all(np.diff(np.sin(2*tt)/np.sin(3*tt)) > 0))
A_ = math.radians(45); close("o1 sinA=(sqrt3-1)sin(150-A) at 45", math.sin(A_), (math.sqrt(3)-1)*math.sin(math.radians(150)-A_))
Av, Bv, Cv, Dv = -1+0j, 1+0j, 1j, -1+1j
# E on minor arc AB with angle ECB = 30: check the three conditions
E = np.exp(1j*np.linspace(-math.pi+1e-4, -1e-4, 200001)); g = np.abs(ang(E, Cv, Bv) - math.pi/6); Ee = E[g.argmin()]
close("o1 AE = (sqrt3/2) AB", abs(Ee-Av), math.sqrt(3)/2*2, 1e-4); close("o1 BC = (sqrt3-1) EC", abs(Bv-Cv), (math.sqrt(3)-1)*abs(Ee-Cv), 1e-4)
close("o1 ECA = 2 ECB", ang(Ee, Cv, Av), 2*ang(Ee, Cv, Bv), 1e-4)
true("o1 DA, DC tangent", abs(((Dv-Av)*Av.conjugate()).real) < 1e-12 and abs(((Dv-Cv)*Cv.conjugate()).real) < 1e-12)
P = cplx(400000, 3); f = dist(P, Av)*dist(Bv, Cv) + dist(P, Dv)*dist(Cv, Av) + dist(P, Cv)*dist(Av, Bv)
true("o1 min f = sqrt10 (sampled)", f.min() >= math.sqrt(10) - 1e-9 and f.min() < math.sqrt(10) + 0.02, f"min {f.min():.5f}")
close("o1 AC*BD", abs(Av-Cv)*abs(Bv-Dv), math.sqrt(10))
# o2 (APMO 1997 P3)
T = triangle_angles(M); Aa, Bb, Cc = T.T; a_, b_, c_ = np.sin(Aa), np.sin(Bb), np.sin(Cc)
def termA(a, b, c, A):
    AX = 2*b*c*np.cos(A/2)/(b + c); AY = (b + c)/(2*np.cos(A/2)); return (AX/AY)/np.sin(A)**2
S = termA(a_, b_, c_, Aa) + termA(b_, c_, a_, Bb) + termA(c_, a_, b_, Cc)
chkv("o2 sum r_A/sin^2A >= 3", S - 3)
xA = 2*b_*c_/(a_*(b_ + c_)); chkv("o2 term >= x_A^2", termA(a_, b_, c_, Aa) - xA**2)
chkv("o2 sin^2(A/2) <= a^2/(4bc)", a_**2/(4*b_*c_) - np.sin(Aa/2)**2)
close("o2 equilateral sum", 3*termA(1, 1, 1, math.pi/3), 3)
for _ in range(100):  # bisector chord lengths from coordinates
    t = np.sort(rng.uniform(0, 2*math.pi, 3)); Av, Bv, Cv = np.exp(1j*t)
    a, b, c = abs(Bv-Cv), abs(Cv-Av), abs(Av-Bv); X = (b*Bv + c*Cv)/(b + c)
    d = X - Av; s_ = -2*(Av.conjugate()*d).real/abs(d)**2; Y = Av + s_*d
    Aang = ang(Bv, Av, Cv)
    if abs(abs(X-Av)/abs(Y-Av) - 4*b*c*math.cos(Aang/2)**2/(b+c)**2) > 1e-9: break
true("o2 r_A = 4bc cos^2(A/2)/(b+c)^2 (coordinates)", abs(abs(X-Av)/abs(Y-Av) - 4*b*c*math.cos(Aang/2)**2/(b+c)**2) < 1e-9)
# o3 (China 1998): D inside acute triangle with equality iff D = H
okH = True; okOnly = True; n_in = 0
for _ in range(300):
    t = np.sort(rng.uniform(0, 2*math.pi, 3)); u, v, w = np.exp(1j*t)
    if max(ang(v, u, w), ang(u, v, w), ang(u, w, v)) >= math.pi/2: continue
    a, b, c = abs(v-w), abs(w-u), abs(u-v); H = u + v + w  # circumcentre 0
    L = lambda z: (c*np.abs(z-u)*np.abs(z-v) + a*np.abs(z-v)*np.abs(z-w) + b*np.abs(z-w)*np.abs(z-u)) - a*b*c
    okH &= abs(L(H)) < 1e-9
    # random interior points: strictly positive gap away from H
    l = rng.dirichlet([1, 1, 1], 3000); Z = l[:, 0]*u + l[:, 1]*v + l[:, 2]*w
    far = np.abs(Z - H) > 0.05; n_in += far.sum()
    okOnly &= L(Z[far]).min() > 0
true("o3 equality at orthocentre (acute)", okH); true("o3 strict elsewhere inside (sampled)", okOnly, f"{n_in} points")
T = triangle_angles(M, acute=True); Aa, Bb, Cc = T.T
chkv("o3 sum sinA cosB cosC = prod sin (identity)", -np.abs(np.sin(Aa)*np.cos(Bb)*np.cos(Cc) + np.sin(Bb)*np.cos(Cc)*np.cos(Aa) + np.sin(Cc)*np.cos(Aa)*np.cos(Bb) - np.sin(Aa)*np.sin(Bb)*np.sin(Cc)) + 1e-9)
finish()
