import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
"""Checks for the archetypes of section c2-quad (chapters/arch/c2-quad.tex)."""
x, y, z, u, dd, k, m, t = sp.symbols('x y z u d k m t', real=True)
a, b, c, d = sp.symbols('a b c d', real=True)
R2 = np.vstack([reals(2), reals(2, s=1e3), reals(2, s=0.3), 1 + 0.01*rng.standard_normal((N, 2))])
R3 = np.vstack([reals(3), reals(3, s=1e3), reals(3, s=0.3)])

# ---- T 01: (x^2+1)(y^2+1) >= (x+y)(xy+1)
chk("01 main", lambda p, q: (p*p+1)*(q*q+1) - (p+q)*(p*q+1), R2)
e01 = sp.expand((x**2+1)*(y**2+1) - (x+y)*(x*y+1))
ident("01 as quadratic in x", e01 - ((y**2-y+1)*x**2 - (y**2+1)*x + (y**2-y+1)))
ident("01 discriminant", (y**2+1)**2 - 4*(y**2-y+1)**2 + (y-1)**2*(3*y**2-2*y+3))
ident("01 x=y=t", e01.subs(y, x) - (x**2+1)*(x-1)**2)
close("01 equality", float(e01.subs({x: 1, y: 1})), 0)
chk("01 var y->-y", lambda p, q: (p*p+1)*(q*q+1) - (p-q)*(1-p*q), R2)
al, be = rng.uniform(-1.5, 1.5, (2, 1000))
true("01 trig reading", np.allclose((np.tan(al)+np.tan(be))*(np.tan(al)*np.tan(be)+1)/((1+np.tan(al)**2)*(1+np.tan(be)**2)), (np.sin(2*al)+np.sin(2*be))/2))

# ---- 02
chk("02", lambda p, q: p*p - p*q + q*q - p - q + 1, R2)
ident("02 discriminant", (y+1)**2 - 4*(y**2-y+1) + 3*(y-1)**2)

# ---- 03 cos a + cos b - cos(a+b) <= 3/2
A = rng.uniform(-20, 20, (N, 2))
chk("03", lambda p, q: 1.5 - (np.cos(p) + np.cos(q) - np.cos(p+q)), A)
ident("03 square form", (sp.Rational(3, 2) - (2*u*dd - (2*u**2 - 1))) - (2*(u - dd/2)**2 + (1 - dd**2)/2))
al, be = rng.uniform(-9, 9, (2, 1000))
true("03 cos a+cos b = 2ud", np.allclose(np.cos(al)+np.cos(be), 2*np.cos((al+be)/2)*np.cos((al-be)/2)))
close("03 equality pi/3", math.cos(math.pi/3)*2 - math.cos(2*math.pi/3), 1.5)
close("03 equality -pi/3 + 2pi", math.cos(-math.pi/3) + math.cos(-math.pi/3 + 2*math.pi) - math.cos(-2*math.pi/3 + 2*math.pi), 1.5)

# ---- 04 embedding inequality
TA = triangle_angles(N); TA = TA[(TA > 1e-6).all(1)]
XYZ = reals(3, len(TA))
chk("04 main", lambda A_, B_, C_, p, q, r: p*p+q*q+r*r - 2*q*r*np.cos(A_) - 2*r*p*np.cos(B_) - 2*p*q*np.cos(C_), np.column_stack([TA, XYZ]))
Bs, Cs = sp.symbols('B C', real=True); As = sp.pi - Bs - Cs
E = y**2 + z**2 - 2*y*z*sp.cos(As) - (z*sp.cos(Bs) + y*sp.cos(Cs))**2 - (z*sp.sin(Bs) - y*sp.sin(Cs))**2
ident("04 E is a square", sp.simplify(sp.expand_trig(sp.expand(E))))
sA = np.sin(TA); lam = rng.uniform(-3, 3, len(TA))
X4 = sA * lam[:, None]
v4 = (X4**2).sum(1) - 2*X4[:,1]*X4[:,2]*np.cos(TA[:,0]) - 2*X4[:,2]*X4[:,0]*np.cos(TA[:,1]) - 2*X4[:,0]*X4[:,1]*np.cos(TA[:,2])
true("04 equality at sines", np.allclose(v4, 0, atol=1e-9))

# ---- T 05: a+b+c=2, ab+bc+ca=1: c in [0,4/3], abc in [0,4/27]
cs = np.linspace(-1, 2, 300001); s_ = 2 - cs; p_ = (cs - 1)**2
okc = cs[s_**2 - 4*p_ >= -1e-12]
close("05 c min 0", okc.min(), 0, 1e-4); close("05 c max 4/3", okc.max(), 4/3, 1e-4)
g = okc*(okc - 1)**2
close("05 abc max 4/27", g.max(), 4/27, 1e-6); close("05 abc min 0", g.min(), 0, 1e-6)
for trip in [(1/3, 1/3, 4/3), (1, 1, 0)]:
    close(f"05 triple {trip} sum", sum(trip), 2); close(f"05 triple {trip} q", trip[0]*trip[1]+trip[1]*trip[2]+trip[2]*trip[0], 1)
ident("05 g' factor", sp.diff(c*(c-1)**2, c) - (c-1)*(3*c-1))
# random real triples with p=2,q=1 via cubic roots t^3-2t^2+t-r
rs = rng.uniform(-0.5, 0.5, 20000); vals = []
for r_ in rs:
    ro = np.roots([1, -2, 1, -r_])
    if np.all(np.abs(ro.imag) < 1e-9): vals.append(r_)
vals = np.array(vals)
true("05 real triples only for abc in [0,4/27]", vals.min() >= -1e-6 and vals.max() <= 4/27 + 1e-6)

# ---- 06 a+b+c=0, sum sq 6 -> |a|<=2
def sample_sum_sq(p, Q, n=N):
    """random real triples with a+b+c=p and a^2+b^2+c^2=Q"""
    e1 = np.array([1, -1, 0]) / math.sqrt(2); e2 = np.array([1, 1, -2]) / math.sqrt(6)
    rad = math.sqrt(Q - p*p/3); th = rng.uniform(0, 2*math.pi, n)
    return p/3 + rad*(np.cos(th)[:, None]*e1 + np.sin(th)[:, None]*e2)
S6 = sample_sum_sq(0, 6)
chk("06 |a|<=2", lambda p, q, r: 2 - np.abs(p), S6)
close("06 max a sampled", S6[:, 0].max(), 2, 1e-6)

# ---- 07 x+y+2z=4, sum sq 4: z in [2/3,2]
nrm = np.array([1, 1, 2]) / math.sqrt(6); cen = 4/6*np.array([1, 1, 2])
rad = math.sqrt(4 - (cen**2).sum())
e1 = np.array([1, -1, 0]) / math.sqrt(2); e2 = np.cross(nrm, e1)
th = rng.uniform(0, 2*math.pi, N); P7 = cen + rad*(np.cos(th)[:, None]*e1 + np.sin(th)[:, None]*e2)
true("07 samples on both surfaces", np.allclose(P7 @ np.array([1, 1, 2]), 4) and np.allclose((P7**2).sum(1), 4))
close("07 z min", P7[:, 2].min(), 2/3, 1e-6); close("07 z max", P7[:, 2].max(), 2, 1e-6)
ident("07 factor", 6*z**2 - 16*z + 8 - 2*(3*z - 2)*(z - 2))

# ---- 08 p=7, q=15: sum of fourth powers in [163, 5297/27]
S8 = sample_sum_sq(7, 49-30)
true("08 samples have q=15", np.allclose((S8.sum(1)**2 - (S8**2).sum(1))/2, 15))
f4 = (S8**4).sum(1)
close("08 fourth powers min", f4.min(), 163, 1e-6); close("08 fourth powers max", f4.max(), 5297/27, 1e-6)
true("08 within", (f4 >= 163 - 1e-9).all() and (f4 <= 5297/27 + 1e-9).all())
close("08 c range min", S8[:, 2].min(), 1, 1e-6); close("08 c range max", S8[:, 2].max(), 11/3, 1e-6)
ident("08 discriminant", (7-c)**2 - 4*(c**2-7*c+15) + (c-1)*(3*c-11))
ident("08 r'(c)", sp.diff(c**3-7*c**2+15*c, c) - (c-3)*(3*c-5))
close("08 r(5/3)", (5/3)**3-7*(5/3)**2+15*5/3, 275/27)
ident("08 fourth power sum", a**4+b**4+c**4 - (((a+b+c)**2-2*(a*b+b*c+c*a))**2 - 2*((a*b+b*c+c*a)**2 - 2*a*b*c*(a+b+c))))
close("08 (3,3,1)", 81+81+1, 163); close("08 (5/3,5/3,11/3)", 2*(5/3)**4+(11/3)**4, 5297/27)

# ---- T 09: x^2+y^2+z^2 >= k(xy+yz) iff |k|<=sqrt2
s2 = math.sqrt(2)
chk("09 k=sqrt2", lambda p, q, r: p*p+q*q+r*r - s2*(p*q+q*r), R3)
chk("09 k=-sqrt2", lambda p, q, r: p*p+q*q+r*r + s2*(p*q+q*r), R3)
ident("09 SOS", x**2+y**2+z**2 - sp.sqrt(2)*(x*y+y*z) - ((y - (x+z)/sp.sqrt(2))**2 + (x-z)**2/2))
kk = 1.4143; true("09 k slightly above fails", 1 + 2 + 1 - kk*(2*s2) < 0)
for n in range(2, 8):
    M = np.diag(np.ones(n-1), 1); M = (M + M.T)/2
    close(f"09 path n={n} best k", 1/np.linalg.eigvalsh(M).max(), 1/math.cos(math.pi/(n+1)))

# ---- 10
chk("10 m=2 all reals", lambda p, q: 2*p*p - 4*p*q + 2*q*q, R2)
true("10 m<2 fails at (1,1)", 2*1.999 - 4 < 0)
chk("10 +4xy, m=0 on quadrant", lambda p, q: 4*p*q, np.abs(R2))

# ---- 11 x^2+y^2+z^2 >= a xy + b yz + c zx  iff |a|,|b|,|c|<=2 and a^2+b^2+c^2+abc<=4
B2 = (4 - a**2)*(4 - c**2) - (2*b + a*c)**2
ident("11 condition expands", sp.expand(B2 - 4*(4 - (a**2 + b**2 + c**2 + a*b*c))))
ident("11 peel x", sp.expand(4*(x**2 + y**2 + z**2 - a*x*y - b*y*z - c*z*x) - ((2*x - a*y - c*z)**2 + (4 - a**2)*y**2 - 2*(2*b + a*c)*y*z + (4 - c**2)*z**2)))
def psd(av, bv, cv):
    M = np.array([[1, -av/2, -cv/2], [-av/2, 1, -bv/2], [-cv/2, -bv/2, 1]]); return np.linalg.eigvalsh(M).min() >= -1e-9
def crit(av, bv, cv): return max(abs(av), abs(bv), abs(cv)) <= 2 + 1e-12 and av*av + bv*bv + cv*cv + av*bv*cv <= 4 + 1e-9
PAR = rng.uniform(-3, 3, (20000, 3))
true("11 criterion matches PSD test", all(psd(*r_) == crit(*r_) for r_ in PAR))
TA = triangle_angles(2000)
true("11 triangle cosines on boundary", all(abs((2*np.cos(t_[2]))**2 + (2*np.cos(t_[0]))**2 + (2*np.cos(t_[1]))**2 + 8*np.cos(t_).prod() - 4) < 1e-9 and psd(2*np.cos(t_[2]), 2*np.cos(t_[0]), 2*np.cos(t_[1])) for t_ in TA))
close("11 (3,sqrt5,-sqrt5) on surface", 9 + 5 + 5 + 3*math.sqrt(5)*(-math.sqrt(5)), 4)
true("11 but not admissible", not psd(3, math.sqrt(5), -math.sqrt(5)) and 1 + 1 - 3 < 0)
bb = rng.uniform(-2, 2, (20000, 2))
true("11 |b| bound via CS", (np.abs(bb[:,0]*bb[:,1]) + np.sqrt((4 - bb[:,0]**2)*(4 - bb[:,1]**2)) <= 4 + 1e-9).all())

# ---- T 12: a(a+b+c)<0 -> b^2>4ac
C3 = reals(3); mk = C3[:, 0]*(C3.sum(1)) < 0
D12 = C3[mk]
true("12 b^2-4ac>0 when a f(1)<0", (D12[:, 1]**2 - 4*D12[:, 0]*D12[:, 2] > 0).all())
ident("12 completing square", a*(a*x**2+b*x+c) - ((a*x + b/2)**2 - (b**2 - 4*a*c)/4))
for f, nm in [(lambda A_, B_, C_: C_*(A_+B_+C_), "c f(1)"), (lambda A_, B_, C_: (A_+B_+C_)*(A_-B_+C_), "f(1)f(-1)"), (lambda A_, B_, C_: A_*(4*A_+2*B_+C_), "a f(2)")]:
    mk2 = f(*C3.T) < 0; D2 = C3[mk2]
    true(f"12 var {nm}<0 -> b^2>4ac", (D2[:, 1]**2 - 4*D2[:, 0]*D2[:, 2] > 0).all())

# ---- 13
ident("13 expansion", (x-a)*(x-b)+(x-b)*(x-c)+(x-c)*(x-a) - (3*x**2 - 2*(a+b+c)*x + (a*b+b*c+c*a)))
ident("13 3f form", 3*(3*x**2 - 2*(a+b+c)*x + (a*b+b*c+c*a)) - ((3*x - (a+b+c))**2 - ((a+b+c)**2 - 3*(a*b+b*c+c*a))))
chk("13 p^2>=3q", lambda p, q, r: (p+q+r)**2 - 3*(p*q+q*r+r*p), R3)

# ---- 14
cc = -(2*a + 3*b)/6
ident("14 discriminant", b**2 - 4*a*cc - ((a+b)**2 + a**2/3))
ident("14 F(1)", (a/3 + b/2 + c) - (2*a + 3*b + 6*c)/6)
AB = reals(2); AB = AB[np.abs(AB[:, 0]) > 1e-3]
ok = True
for A_, B_ in AB[:3000]:
    C_ = -(2*A_ + 3*B_)/6; ro = np.roots([A_, B_, C_])
    ok &= any(abs(r_.imag) < 1e-9 and 0 < r_.real < 1 for r_ in ro)
true("14 root in (0,1)", ok)
true("14 no double root possible: 3t^2-3t+1 has no real root", 9 - 12 < 0)

# ---- 15 |f|<=1 on [-1,1] -> |a|+|b|+|c|<=3
xs = np.linspace(-1, 1, 401)
cand = rng.uniform(-3, 3, (200000, 3))
vals = np.abs(cand[:, :1]*xs**2 + cand[:, 1:2]*xs + cand[:, 2:3]).max(1)
good = cand[vals <= 1]
true("15 sampled admissible f have sum<=3", (np.abs(good).sum(1) <= 3 + 1e-9).all() and len(good) > 100)
close("15 2x^2-1 attains", 2 + 0 + 1, 3)
true("15 2x^2-1 admissible", np.abs(2*xs**2 - 1).max() <= 1 + 1e-12)
ident("15 interpolation a+b", (a + b + c) - c - (a + b)); ident("15 interpolation a-b", (a - b + c) - c - (a - b))

# ---- 16 decoy: (m-2)x^2+2(m-2)x+4>0
Xs = np.linspace(-50, 50, 200001)
def pos_all(mv): return ((mv-2)*Xs**2 + 2*(mv-2)*Xs + 4 > 0).all()
true("16 m=2 works (missed by discriminant)", pos_all(2.0))
true("16 m in (2,6) works", all(pos_all(mv) for mv in np.linspace(2.01, 5.99, 50)))
true("16 m=6 fails at x=-1", (6-2)*1 - 2*(6-2) + 4 == 0)
true("16 m<2 fails", not any(pos_all(mv) for mv in [1.9, 0, -3]))
ident("16 discriminant", (m-2)**2 - 4*(m-2) - (m-2)*(m-6))

# ---- 17 decoy x^4+px^2y^2+y^4
chk("17 p=3 works", lambda p, q: p**4 + 3*p*p*q*q + q**4, R2)
true("17 but discriminant test p^2<=4 fails for p=3", 9 > 4)
chk("17 p=-2", lambda p, q: p**4 - 2*p*p*q*q + q**4, R2)
true("17 p<-2 fails at (1,1)", 2 - 2.01 < 0)

# ---- 18 x^2+xy+y^2=3 -> x^2-xy+y^2 in [1,9]
th = rng.uniform(0, 2*math.pi, N)
# parametrise the ellipse: rotate by 45 deg: x=(U-V)/sqrt2, y=(U+V)/sqrt2: (3U^2+V^2)/2 = 3
U = np.sqrt(2)*np.cos(th); V = np.sqrt(6)*np.sin(th); X18 = (U - V)/math.sqrt(2); Y18 = (U + V)/math.sqrt(2)
true("18 on ellipse", np.allclose(X18**2 + X18*Y18 + Y18**2, 3))
T18 = X18**2 - X18*Y18 + Y18**2
close("18 min 1", T18.min(), 1, 1e-6); close("18 max 9", T18.max(), 9, 1e-6)

# ---- 19 min 1
chk("19 >=1", lambda p, q: p*p + 5*q*q - 4*p*q + 2*p - 6*q + 3 - 1, R2)
ident("19 SOS", x**2 + 5*y**2 - 4*x*y + 2*x - 6*y + 3 - ((x - 2*y + 1)**2 + (y - 1)**2 + 1))

# ---- 20 range of (x+y)/(x^2+y^2+1)
f20 = lambda p, q: (p+q)/(p*p+q*q+1)
chk("20 <= 1/sqrt2", lambda p, q: 1/math.sqrt(2) - f20(p, q), R2)
chk("20 >= -1/sqrt2", lambda p, q: f20(p, q) + 1/math.sqrt(2), R2)
close("20 max", f20(1/math.sqrt(2), 1/math.sqrt(2)), 1/math.sqrt(2))
ident("20 vertex value", (4*k**2*y**2 - 4*k*y + 4*k**2 - 1).subs(y, 1/(2*k)) - (4*k**2 - 2))

# ---- 21 x+y+z=0: (sum sq)^3 >= 6 (sum cubes)^2
Z = reals(3); Z = Z - Z.mean(1, keepdims=True)
chk("21 main", lambda p, q, r: (p*p+q*q+r*r)**3 - 6*(p**3+q**3+r**3)**2, Z)
ident("21 factor 1", z**3 - 3*z - 2 - (z - 2)*(z + 1)**2)
ident("21 factor 2", z**3 - 3*z + 2 - (z + 2)*(z - 1)**2)
close("21 equality (2,-1,-1)", 6**3 - 6*(8 - 1 - 1)**2, 0)
ident("21 sum cubes = 3xyz", (x**3 + y**3 + (-x-y)**3) - 3*x*y*(-x-y))

# ======== Olympiad problems (c2quad-o*) ========
# o1 Romania District 2001: x^2+(a+b+c)x+lam(ab+bc+ca)=0
P1 = pos3(); T1 = triangles()
chk("o1 (a) disc >= 0 for lam=3/4", lambda p, q, r: (p+q+r)**2 - 3*(p*q+q*r+r*p), P1)
chk("o1 (b) disc < 0 for lam=1 on triangles", lambda p, q, r: 4*(p*q+q*r+r*p) - (p+q+r)**2, T1)
ident("o1 Ravi: 4q-p^2 = 4(xy+yz+zx)", sp.expand((4*((y+z)*(z+x)+(z+x)*(x+y)+(x+y)*(y+z)) - (2*(x+y+z))**2) - 4*(x*y+y*z+z*x)))
# o2 India TST 2012: a>=b, c>=d => (x+a)(x+d)+(x+b)(x+c)=0 has real roots
R4 = reals(4); R4 = R4[(R4[:, 0] >= R4[:, 1]) & (R4[:, 2] >= R4[:, 3])]
chk("o2 discriminant >= 0", lambda A, B, C, D: (A+B+C+D)**2 - 8*(A*D+B*C), R4)
ident("o2 f(-c)", ((x+a)*(x+d)+(x+b)*(x+c)).subs(x, -c) - (a-c)*(d-c))
ident("o2 f(-a)", ((x+a)*(x+d)+(x+b)*(x+c)).subs(x, -a) - (b-a)*(c-a))
# o4 Iran 2nd round 2009: |p|<=1 at -1,0,1 => |p|<=5/4 on [-1,1]
P3 = rng.uniform(-1, 1, (N, 3)); xx = rng.uniform(-1, 1, N)
L = lambda pm, p0, pp, s: pm*s*(s-1)/2 + p0*(1-s*s) + pp*s*(s+1)/2
chk("o4 |p(x)| <= 5/4", lambda pm, p0, pp, s: 1.25 - np.abs(L(pm, p0, pp, s)), np.column_stack([P3, xx]))
ident("o4 Lagrange", sp.expand(((a*x**2+b*x+c).subs(x, -1))*x*(x-1)/2 + c*(1-x**2) + ((a*x**2+b*x+c).subs(x, 1))*x*(x+1)/2 - (a*x**2+b*x+c)))
close("o4 equality 1+x-x^2 at 1/2", 1 + 0.5 - 0.25, 1.25)
# o6 Greece 1995: root t>1 of a t^2+(c-b)t+(e-d)=0 => P(sqrt t)P(-sqrt t) = (bt+d)^2(1-t)
e_, s_ = sp.symbols('e s', real=True)
Pq = lambda X: a*X**4 + b*X**3 + c*X**2 + d*X + e_
ident("o6 product identity", sp.expand((Pq(s_)*Pq(-s_) - (b*s_**2+d)**2*(1-s_**2)).subs(e_, -a*s_**4 - (c-b)*s_**2 + d)))
# o3 Baltic Way 2009: sum x_i^2 >= (x_1+...+x_{n-1}) x_n for all reals iff n <= 5
for n in range(2, 6):
    Xn = reals(n)
    chk(f"o3 holds n={n}", lambda *c_: sum(ci*ci for ci in c_) - sum(c_[:-1])*c_[-1], Xn)
for n in range(6, 10):
    v = [1.0]*(n-1) + [(n-1)/2]
    true(f"o3 fails n={n}", sum(t_*t_ for t_ in v) - (n-1)*v[-1] < 0)
ident("o3 n=5 square", sp.expand(u**2/4 + x**2 - u*x - (x - u/2)**2))
# o5 Czech-Slovak 2011: x+y+z=12, x^2+y^2+z^2=54
ang = rng.uniform(0, 2*math.pi, N)
# points: centre (4,4,4), radius sqrt(54-48)=sqrt6 on plane x+y+z=12
e1 = np.array([1, -1, 0])/math.sqrt(2); e2 = np.array([1, 1, -2])/math.sqrt(6)
Pts = 4 + math.sqrt(6)*(np.outer(np.cos(ang), e1) + np.outer(np.sin(ang), e2))
true("o5 constraint", np.allclose(Pts.sum(1), 12) and np.allclose((Pts**2).sum(1), 54))
pr = np.column_stack([Pts[:, 0]*Pts[:, 1], Pts[:, 1]*Pts[:, 2], Pts[:, 2]*Pts[:, 0]])
true("o5 (a) 9 <= xy <= 25", pr.min() >= 9 - 1e-9 and pr.max() <= 25 + 1e-9, f"[{pr.min():.6f},{pr.max():.6f}]")
true("o5 (b) min<=3, max>=5", (Pts.min(1) <= 3 + 1e-9).all() and (Pts.max(1) >= 5 - 1e-9).all())
ident("o5 xy as function of z", sp.expand(45 - z*(12 - z) - ((z - 6)**2 + 9)))
ident("o5 cubic shifted", sp.expand((t-3)**2*(t-6) - (t**3 - 12*t**2 + 45*t - 54)))
ident("o5 cubic shifted 2", sp.expand((t-5)**2*(t-2) - (t**3 - 12*t**2 + 45*t - 50)))
# o7 All-Russian 2006: identities behind b <= -1/4
r1, r2, x1, x3, aa, bb = sp.symbols('r1 r2 x1 x3 aa bb', real=True)
ff = lambda X: X**2 + aa*X + bb
# from f(x1)=r1, f(x3)=r2, r1+r2=-aa, x3=-1-x1: b = -(x1^2+x3^2)/2
sol = sp.solve([ff(x1) - r1, ff(-1-x1) - r2, r1 + r2 + aa], [r1, r2, bb], dict=True)[0]
ident("o7 case 2: b = -(x1^2+x3^2)/2", sol[bb] + (x1**2 + (-1-x1)**2)/2)
ident("o7 x1^2+x3^2 - (x1+x3)^2/2", x1**2 + x3**2 - (x1+x3)**2/2 - (x1-x3)**2/2)
# case a=1: f(x)=r has two real roots iff r > b - 1/4 ; need smaller root of t^2+t+b
bs = np.linspace(-5, 0.249, 20001); D = np.sqrt(1-4*bs); rmin = (-1-D)/2
okb = bs[rmin > bs - 0.25]
true("o7 case 1 forces b < -1/4", okb.size > 0 and okb.max() < -0.25, f"max b={okb.max():.5f}")
close("o7 case 1 threshold", -(3+2*math.sqrt(3))/4, -(3+2*math.sqrt(3))/4)
# brute force: build every configuration from (a, x1) with x3=-1-x1 (case 2) or a=1 (case 1)
def ffroots(av, bv):
    co = [float(cc) for cc in sp.Poly(sp.expand(ff(ff(x))).subs({aa: av, bb: bv}), x).all_coeffs()]
    return np.roots(co)
okc = True; cnt = 0
for _ in range(3000):
    av, x1v = rng.uniform(-6, 6), rng.uniform(-6, 6)
    bv = -(x1v**2 + (1 + x1v)**2)/2
    rts = ffroots(av, bv)
    if np.all(np.abs(rts.imag) < 1e-7) and np.min(np.diff(np.sort(rts.real))) > 1e-6:
        cnt += 1; okc &= bv <= -0.25
for bv in rng.uniform(-10, 0.25, 3000):
    rts = ffroots(1.0, bv)
    if np.all(np.abs(rts.imag) < 1e-7) and np.min(np.diff(np.sort(rts.real))) > 1e-6:
        cnt += 1; okc &= bv <= -0.25
true("o7 sampled configurations have b <= -1/4", okc and cnt > 100, f"{cnt} configurations")
# o8 ISL 1996: |p|<=1 on [-1,1] for cubic => |a|+|b|+|c|+|d| <= 7
pc = lambda X: a*X**3 + b*X**2 + c*X + d
h = sp.Rational(1, 2)
ident("o8 a+b+c-d", sp.Rational(4, 3)*pc(1) + sp.Rational(1, 3)*pc(-1) - sp.Rational(4, 3)*pc(h) - sp.Rational(4, 3)*pc(-h) - (a+b+c-d))
ident("o8 a+b-c+d", sp.Rational(4, 3)*pc(1) - sp.Rational(1, 3)*pc(-1) - sp.Rational(8, 3)*pc(h) + sp.Rational(8, 3)*pc(-h) - (a+b-c+d))
ident("o8 a+b-c-d", sp.Rational(5, 3)*pc(1) - 4*pc(h) + sp.Rational(4, 3)*pc(-h) - (a+b-c-d))
close("o8 Chebyshev 4x^3-3x attains 7", 4 + 3, 7)
grid = np.linspace(-1, 1, 2001); T3c = 4*grid**3 - 3*grid
true("o8 |T3| <= 1 on [-1,1]", np.abs(T3c).max() <= 1 + 1e-12)

finish()
