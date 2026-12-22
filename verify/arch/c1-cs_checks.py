import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section 1.3 (Cauchy-Schwarz): Engel, weights, root sums, reverse reading, upper bounds.
a, b, c, d, x, y, z, t = sp.symbols('a b c d x y z t', real=True)
P3 = pos3(); P4 = pos(4)
def one(): return np.exp(rng.uniform(-6, 6, (N, 1)))
def cyc3(f, a, b, c): return f(a, b, c) + f(b, c, a) + f(c, a, b)

# T01 sum a/(b+2c+3d) >= 2/3 (four variables, cyclic)
def s01(a, b, c, d): return a/(b + 2*c + 3*d) + b/(c + 2*d + 3*a) + c/(d + 2*a + 3*b) + d/(a + 2*b + 3*c)
chk("T01", lambda a, b, c, d: s01(a, b, c, d) - 2/3, P4)
den = a*(b + 2*c + 3*d) + b*(c + 2*d + 3*a) + c*(d + 2*a + 3*b) + d*(a + 2*b + 3*c)
e2 = a*b + a*c + a*d + b*c + b*d + c*d
ident("T01 denominator sum = 4 e2", den - 4*e2)
ident("T01 3e1^2-8e2 = sum of squares", 3*(a + b + c + d)**2 - 8*e2 - sum((u - w)**2 for u, w in [(a, b), (a, c), (a, d), (b, c), (b, d), (c, d)]))
close("T01 equality", s01(1, 1, 1, 1), 2/3)

pp, qq, rr = sp.symbols("p q r")
den2 = a*(pp*b + qq*c + rr*d) + b*(pp*c + qq*d + rr*a) + c*(pp*d + qq*a + rr*b) + d*(pp*a + qq*b + rr*c)
ident("T01 variation general denominators", den2 - ((pp + rr)*(a + c)*(b + d) + 2*qq*(a*c + b*d)))

# T02 sum 1/(a+b) >= 9/(2(a+b+c))
chk("T02", lambda a, b, c: 1/(a + b) + 1/(b + c) + 1/(c + a) - 9/(2*(a + b + c)), P3)

# T03 sum a/(b+c)^2 >= 9/(4(a+b+c))
chk("T03", lambda a, b, c: cyc3(lambda a, b, c: a/(b + c)**2, a, b, c) - 9/(4*(a + b + c)), P3)

# T04 a+2b+3c=1: sqrt a + sqrt b + sqrt c <= sqrt(11/6)
W = pos3(); W = W / (W[:, 0] + 2*W[:, 1] + 3*W[:, 2])[:, None]
chk("T04", lambda a, b, c: math.sqrt(11/6) - (np.sqrt(a) + np.sqrt(b) + np.sqrt(c)), W)
ae, be, ce = 6/11, 3/22, 2/33
close("T04 constraint at eq", ae + 2*be + 3*ce, 1)
close("T04 value at eq", math.sqrt(ae) + math.sqrt(be) + math.sqrt(ce), math.sqrt(11/6))

for kk in (2.0, 5.0):
    bb = 1/(kk*kk + kk); aa = kk*kk*bb
    close(f"T04 variation k={kk}", math.sqrt(aa) + math.sqrt(bb), math.sqrt(1 + 1/kk)); close(f"T04 variation constraint k={kk}", aa + kk*bb, 1)

# T05 a+b+c=1: a^2+2b^2+3c^2 >= 6/11 (all reals)
Rr = reals(3); Rr = Rr[np.abs(Rr.sum(1)) > 1e-3]; Rr = Rr / Rr.sum(1, keepdims=True)
chk("T05", lambda a, b, c: a*a + 2*b*b + 3*c*c - 6/11, Rr)
close("T05 value", (6/11)**2 + 2*(3/11)**2 + 3*(2/11)**2, 6/11)

# T06 x^2+xy+y^2=3: |x+2y| <= 2 sqrt3
u, v = sp.symbols('u v', real=True)
ident("T06 completed square", x**2 + x*y + y**2 - ((x + y/2)**2 + (sp.sqrt(3)*y/2)**2))
ident("T06 linear form", x + 2*y - ((x + y/2) + sp.sqrt(3)*(sp.sqrt(3)*y/2)))
th = np.linspace(0, 2*math.pi, 400001)
U = math.sqrt(3)*np.cos(th); V = math.sqrt(3)*np.sin(th); Yv = 2*V/math.sqrt(3); Xv = U - Yv/2
close("T06 constraint param", (Xv**2 + Xv*Yv + Yv**2).max(), 3)
close("T06 max", (Xv + 2*Yv).max(), 2*math.sqrt(3))
close("T06 at (0,sqrt3)", 0 + 2*math.sqrt(3), 2*math.sqrt(3))

# T07 a+b+c=1: sum sqrt(a+bc) <= 2
N1 = norm_sum(nonneg3(), 1)
chk("T07", lambda a, b, c: 2 - (np.sqrt(a + b*c) + np.sqrt(b + c*a) + np.sqrt(c + a*b)), N1)
ident("T07 factor", (a*(a + b + c) + b*c) - (a + b)*(a + c))
close("T07 equality", 3*math.sqrt(1/3 + 1/9), 2)

# T08 3 sqrt(x-1) + 4 sqrt(5-x) <= 10, at x = 61/25
Xg = np.linspace(1, 5, 400001)
close("T08 max", (3*np.sqrt(Xg - 1) + 4*np.sqrt(5 - Xg)).max(), 10)
close("T08 at 61/25", 3*math.sqrt(61/25 - 1) + 4*math.sqrt(5 - 61/25), 10)

# T09 x,y,z in [0,1]: sqrt(xyz) + sqrt((1-x)(1-y)(1-z)) <= 1
U3 = rng.uniform(0, 1, (N, 3)); U3[:N//10] = np.round(U3[:N//10])
chk("T09", lambda x, y, z: 1 - np.sqrt(x*y*z) - np.sqrt((1 - x)*(1 - y)*(1 - z)), U3)
ident("T09 key identity", 1 - (y*z + (1 - y)*(1 - z)) - (y*(1 - z) + z*(1 - y)))
close("T09 equality (1,1,1)", 1 + 0, 1)
true("T09 strict at (1/2,1/2,1/2)", 2*math.sqrt(1/8) < 1)

# T10 x+y+z=5, xy+yz+zx=3: -1 <= z <= 13/3
ident("T10 quadratic", sp.expand(3*z**2 - 10*z - 13) - sp.expand((3*z - 13)*(z + 1)))
for zz, xx in ((13/3, 1/3), (-1, 3)):
    close(f"T10 z={zz:.3f} sum", 2*xx + zz, 5); close(f"T10 z={zz:.3f} e2", xx*xx + 2*xx*zz, 3)
# sample: pick z, solve for x,y real
Z = rng.uniform(-3, 6, 200000); s = 5 - Z; pr = 3 - Z*s; disc = s*s - 4*pr
inside = (Z >= -1) & (Z <= 13/3); far = np.abs(disc) > 1e-6
true("T10 real x,y only for z in [-1,13/3]", np.all(((disc >= 0) == inside)[far]))

# T11 x+y+z=3, x^2+y^2+z^2=3 => (1,1,1)
ident("T11 identity", 3*(x**2 + y**2 + z**2) - (x + y + z)**2 - ((x - y)**2 + (y - z)**2 + (z - x)**2))

# T12 box: a+b+c=6, ab+bc+ca=11, max edge 2+2/sqrt3
cm = 2 + 2/math.sqrt(3); am = (6 - cm)/2
close("T12 sum", 2*am + cm, 6); close("T12 e2", am*am + 2*am*cm, 11)
true("T12 others positive", am > 0, f"a=b={am:.4f}")
ident("T12 quadratic", sp.expand(2*(14 - z**2) - (6 - z)**2) - sp.expand(-(3*z**2 - 12*z + 8)))

# T13 sum a/(2a+b) <= 1
chk("T13", lambda a, b, c: 1 - cyc3(lambda a, b, c: a/(2*a + b), a, b, c), P3)
ident("T13 complement", a/(2*a + b) - (sp.Rational(1, 2) - b/(2*(2*a + b))))
ident("T13 Engel denominator", (b**2 + 2*a*b) + (c**2 + 2*b*c) + (a**2 + 2*c*a) - (a + b + c)**2)

chk("T13 companion", lambda a, b, c: cyc3(lambda a, b, c: a/(a + 2*b), a, b, c) - 1, P3)
chk("T13 a/(a+b) between 1 and 2", lambda a, b, c: np.minimum(cyc3(lambda a, b, c: a/(a + b), a, b, c) - 1, 2 - cyc3(lambda a, b, c: a/(a + b), a, b, c)), P3)

# T14 sum ab/(a+b+2c) <= (a+b+c)/4
chk("T14", lambda a, b, c: (a + b + c)/4 - cyc3(lambda a, b, c: a*b/(a + b + 2*c), a, b, c), P3)
ap, bp, cp = sp.symbols('a b c', positive=True)
up = sum(f/4*(1/g1 + 1/g2) for f, g1, g2 in [(ap*bp, ap + cp, bp + cp), (bp*cp, bp + ap, cp + ap), (cp*ap, cp + bp, ap + bp)])
ident("T14 split sums to (a+b+c)/4", up - (ap + bp + cp)/4)
chk("T14 two-term", lambda a, b, c: (1/a + 1/b)/4 - 1/(a + b), P3)

# T15 sum x/(x+sqrt((x+y)(x+z))) <= 1
chk("T15", lambda x, y, z: 1 - cyc3(lambda x, y, z: x/(x + np.sqrt((x + y)*(x + z))), x, y, z), P3)
chk("T15 CS step", lambda x, y, z: np.sqrt((x + y)*(x + z)) - (np.sqrt(x*z) + np.sqrt(x*y)), P3)
close("T15 equality", 3*(1/(1 + 2)), 1)

# T16 decoy: x+2y=1: 2/x + 1/y >= 8; naive bound (1+sqrt2)^2
Q2 = pos(2); Q2 = Q2 / (Q2[:, 0] + 2*Q2[:, 1])[:, None]
chk("T16", lambda x, y: 2/x + 1/y - 8, Q2)
close("T16 equality", 2/0.5 + 1/0.25, 8)
true("T16 naive bound strictly smaller", (1 + math.sqrt(2))**2 < 8, f"{(1+math.sqrt(2))**2:.4f}")
true("T16 naive never attained: x+y<1", (Q2.sum(1) < 1).all())

# T17 (a+b+c+d)(1/a+1/b+4/c+16/d) >= 64
chk("T17", lambda a, b, c, d: (a + b + c + d)*(1/a + 1/b + 4/c + 16/d) - 64, P4)
close("T17 equality 1:1:2:4", (1 + 1 + 2 + 4)*(1 + 1 + 2 + 4), 64)

# T18 sum (a/(b+c))^2 >= 3/4
chk("T18", lambda a, b, c: cyc3(lambda a, b, c: (a/(b + c))**2, a, b, c) - 0.75, P3)

# T19 largest k: a^2+b^2+c^2 >= (2/sqrt5)(ab+2bc)
k19 = 2/math.sqrt(5)
chk("T19", lambda a, b, c: a*a + b*b + c*c - k19*(a*b + 2*b*c), reals(3))
close("T19 equality (1,sqrt5,2)", (1 + 5 + 4)/(math.sqrt(5) + 2*math.sqrt(5)*2), k19)
X = reals(3); r = (X[:, 0]*X[:, 1] + 2*X[:, 1]*X[:, 2])/(X**2).sum(1)
true("T19 sampled max ratio <= sqrt5/2", r.max() <= math.sqrt(5)/2 + 1e-12, f"{r.max():.6f}")

# T20 ax+by+cz + |u||v| >= (2/3)(a+b+c)(x+y+z)
R6 = reals(6)
def f20(a, b, c, x, y, z):
    return a*x + b*y + c*z + np.sqrt((a*a + b*b + c*c)*(x*x + y*y + z*z)) - 2/3*(a + b + c)*(x + y + z)
chk("T20", f20, R6)
# reflection has the same length and gives the identity u.w = 2(u.e)(v.e) - u.v
vx, vy, vz = sp.symbols('vx vy vz', real=True)
S = vx + vy + vz
w = [sp.Rational(2, 3)*S - vx, sp.Rational(2, 3)*S - vy, sp.Rational(2, 3)*S - vz]
ident("T20 |w|=|v|", sum(wi**2 for wi in w) - (vx**2 + vy**2 + vz**2))
ident("T20 u.w", a*w[0] + b*w[1] + c*w[2] - (sp.Rational(2, 3)*(a + b + c)*S - (a*vx + b*vy + c*vz)))
vv = np.array([1.0, 2.0, -0.5]); ww = 2/3*vv.sum() - vv
close("T20 equality at u=w", f20(*ww, *vv), 0)


# ---- Olympiad problems ----
A_, B_, C_ = sp.symbols('A_ B_ C_', positive=True)
# O1 Canada 2008
S1 = norm_sum(pos(3), 1.0)
chk("O1 Canada2008", lambda a, b, c: 1.5 - ((a-b*c)/(a+b*c) + (b-c*a)/(b+c*a) + (c-a*b)/(c+a*b)), S1)
ident("O1 complement", (A_ - B_*C_)/(A_ + B_*C_) - (1 - 2*B_*C_/(A_ + B_*C_)))
ident("O1 (sum ab)^2 = sum a^2b^2 + 2abc(a+b+c)", (A_*B_+B_*C_+C_*A_)**2 - (A_**2*B_**2+B_**2*C_**2+C_**2*A_**2 + 2*A_*B_*C_*(A_+B_+C_)))
chk("O1 Engel bound >= 3/4", lambda a, b, c: (a*b+b*c+c*a)**2/(3*a*b*c + a*a*b*b + b*b*c*c + c*c*a*a) - 0.75, S1)
th = np.array([1/3])
close("O1 equality", ((th-th*th)/(th+th*th)*3)[0], 1.5)
# O2 USAMO 2009: sample near the boundary; any sample satisfying the hypothesis has max<=4min
for nn in [2, 3, 5, 8]:
    Z = np.exp(rng.uniform(-1.6, 1.6, (N, nn)))
    hyp = Z.sum(1)*(1/Z).sum(1) <= (nn + 0.5)**2
    r = Z.max(1)/Z.min(1)
    true(f"O2 USAMO2009 n={nn}", np.all(r[hyp] <= 4 + 1e-9), f"{hyp.sum()} samples, max ratio {r[hyp].max() if hyp.any() else 0:.4f}")
    ex = np.array([4.0, 1.0] + [2.0]*(nn - 2))
    close(f"O2 sharp example n={nn}", ex.sum()*(1/ex).sum(), (nn + 0.5)**2)
tt = sp.symbols('tt', positive=True)
ident("O2 quadratic", 4*(tt + 1/tt - sp.Rational(17, 4))*tt - (tt - 4)*(4*tt - 1))
# O3 ISL 2009 A4: sample a,b,c with ab+bc+ca <= 3abc, i.e. 1/a+1/b+1/c <= 3
Q = pos(3)
Q = Q[(1/Q).sum(1) <= 3]
def isl09a4(a, b, c):
    L = np.sqrt((a*a+b*b)/(a+b)) + np.sqrt((b*b+c*c)/(b+c)) + np.sqrt((c*c+a*a)/(c+a)) + 3
    R = np.sqrt(2)*(np.sqrt(a+b) + np.sqrt(b+c) + np.sqrt(c+a))
    return R - L
chk("O3 ISL2009A4", isl09a4, Q)
Qb = pos(3); Qb = Qb*((1/Qb).sum(1, keepdims=True)/3)   # scale so that sum 1/a = 3 exactly (boundary)
chk("O3 ISL2009A4 boundary", isl09a4, Qb)
ident("O3 partner radicands", (A_**2+B_**2)/(A_+B_) + 2*A_*B_/(A_+B_) - (A_+B_))
close("O3 equality (1,1,1)", isl09a4(np.array([1.0]), np.array([1.0]), np.array([1.0]))[0], 0)
# O4 USAMO 2013: LHS >= RHS always; the family gives equality
def u13(x, y, z):
    m = np.minimum(np.minimum(np.sqrt(x + x*y*z), np.sqrt(y + x*y*z)), np.sqrt(z + x*y*z))
    return m - (np.sqrt(x-1) + np.sqrt(y-1) + np.sqrt(z-1))
G = 1 + np.exp(rng.uniform(-8, 3, (N, 3)))
chk("O4 USAMO2013 min >= sum", u13, G)
ts = np.exp(rng.uniform(-3, 3, 2000))
fx = 1 + ts**2/(ts**2 + 1)**2; fy = 1 + 1/ts**2; fz = 1 + ts**2
dev = max(np.max(np.abs(u13(fx, fy, fz))), np.max(np.abs(u13(fz, fx, fy))), np.max(np.abs(u13(fy, fz, fx))))
true("O4 solution family gives equality", dev < 1e-9, f"max dev {dev:.1e}")

finish()
