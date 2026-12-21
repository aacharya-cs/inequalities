import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
"""Checks for the archetypes of section c2-trig (chapters/arch/c2-trig.tex)."""
pi = math.pi
x, y, z, u, v, w, t = sp.symbols('x y z u v w t', real=True)
a, b, c, d = sp.symbols('a b c d', real=True)

# acute and general triangles (angles), with near-degenerate samples included by triangle_angles
AC = triangle_angles(acute=True)
TR = triangle_angles()
def tanacute():  # x+y+z=xyz, x,y,z>0
    return np.tan(AC)
def halftan():   # xy+yz+zx=1, x,y,z>0
    return np.tan(TR / 2)

# ---- T: c2trig-01  sum x/sqrt(1+x^2) <= 3sqrt3/2 under x+y+z=xyz
X = tanacute(); xs, ys, zs = X.T
true("01 constraint holds on samples", np.allclose(xs + ys + zs, xs * ys * zs, rtol=1e-8))
chk("01 sum sin <= 3sqrt3/2", lambda p, q, r: 3*math.sqrt(3)/2 - sum(s/np.sqrt(1+s*s) for s in (p, q, r)), X)
close("01 equality at sqrt3", 3*math.sqrt(3)/math.sqrt(4), 3*math.sqrt(3)/2)
ident("01 tan*cos = sin", sp.tan(t)*sp.cos(t) - sp.sin(t))
chk("01 var sum sin^2 <= 9/4", lambda p, q, r: 9/4 - sum(s*s/(1+s*s) for s in (p, q, r)), X)

# ---- 02  a^2+b^2+c^2+abc=4 -> a+b+c<=3   (a=2cos A, acute)
A2 = 2*np.cos(AC)
true("02 constraint", np.allclose((A2**2).sum(1) + A2.prod(1), 4))
chk("02 a+b+c<=3", lambda p, q, r: 3 - (p + q + r), A2)
ident("02 scaling", ((2*x)**2 + (2*y)**2 + (2*z)**2 + 8*x*y*z - 4) - 4*(x**2+y**2+z**2+2*x*y*z-1))
# also: solve c from a,b directly (positive root) to sample independently
P = rng.uniform(0.01, 1.99, (N, 2)); pa, pb = P.T
pc = (-pa*pb + np.sqrt(pa**2*pb**2 - 4*(pa**2 + pb**2 - 4))) / 2
m = pc > 0
chk("02 a+b+c<=3 (direct)", lambda p, q, r: 3 - (p+q+r), np.column_stack([pa[m], pb[m], pc[m]]))

# ---- 03  sum (sqrt(1+a^2)-1)/a >= sqrt3, a+b+c=abc
chk("03 half-angle sum >= sqrt3", lambda p, q, r: sum((np.sqrt(1+s*s)-1)/s for s in (p, q, r)) - math.sqrt(3), X)
ident("03 (sec-1)/tan = tan(t/2)", sp.simplify(sp.expand_trig((1/sp.cos(2*t) - 1)/sp.tan(2*t) - sp.tan(t))))
close("03 equality", 3*(2-1)/math.sqrt(3), math.sqrt(3))

# ---- 04  xy+yz+zx >= 3 + sum sqrt(1+x^2), x+y+z=xyz
chk("04 main", lambda p, q, r: p*q + q*r + r*p - 3 - sum(np.sqrt(1+s*s) for s in (p, q, r)), X)
ident("04 1+x^2 factor (x=1/u, uv+vw+wu=1)", (1 + 1/u**2) - (u + v)*(u + w)/u**2 - (1 - (u*v+v*w+w*u))/u**2)
ident("04 q in u,v,w", (u+v+w)*(u*v+v*w+w*u)/(u*v*w) - (3 + (v+w)/u + (w+u)/v + (u+v)/w))
close("04 equality", 9, 3 + 3*2)

# ---- T: c2trig-05  x(1-x^2)/(1+x^2)^2 in [-1/4,1/4]
R1 = np.concatenate([reals(1).ravel(), rng.standard_normal(N) * 1e3, rng.uniform(-3, 3, N)])[:, None]
f05 = lambda s: s*(1-s*s)/(1+s*s)**2
chk("05 upper 1/4", lambda s: 0.25 - f05(s), R1)
chk("05 lower -1/4", lambda s: f05(s) + 0.25, R1)
ident("05 = sin(4t)/4", (sp.tan(t)*(1-sp.tan(t)**2)/(1+sp.tan(t)**2)**2 - sp.sin(4*t)/4).rewrite(sp.tan))
for xv, val in [(math.sqrt(2)-1, .25), (-1-math.sqrt(2), .25), (1-math.sqrt(2), -.25), (1+math.sqrt(2), -.25)]:
    close(f"05 extremum at {xv:.4f}", f05(xv), val)
ident("05 var cos4", ((1-6*sp.tan(t)**2+sp.tan(t)**4)/(1+sp.tan(t)**2)**2 - sp.cos(4*t)).rewrite(sp.tan))

# ---- 06  (3x-x^3)/(1+x^2)^{3/2} = sin 3t
f06 = lambda s: (3*s - s**3)/(1+s*s)**1.5
chk("06 <=1", lambda s: 1 - f06(s), R1); chk("06 >=-1", lambda s: f06(s) + 1, R1)
close("06 max at 1/sqrt3", f06(1/math.sqrt(3)), 1); close("06 min at -1/sqrt3", f06(-1/math.sqrt(3)), -1)
ident("06 sin3t", (3*sp.sin(t)*sp.cos(t)**2 - sp.sin(t)**3) - sp.sin(3*t))

# ---- 07  chordal triangle inequality
D = lambda p, q: np.abs(p-q)/np.sqrt((1+p*p)*(1+q*q))
R3 = np.vstack([reals(3), reals(3, s=1e3), reals(3, s=0.5)])
chk("07 triangle inequality", lambda p, q, r: D(p, r) + D(r, q) - D(p, q), R3)
al, be = rng.uniform(-1.5, 1.5, (2, 1000))
true("07 d = |sin(al-be)|", np.allclose(D(np.tan(al), np.tan(be)), np.abs(np.sin(al-be))))
# equality only at z=x or z=y: margin is positive away from them
S = reals(3, 50000, 3); gap = D(S[:,0], S[:,2]) + D(S[:,2], S[:,1]) - D(S[:,0], S[:,1])
far = (np.abs(S[:,2]-S[:,0]) > .1) & (np.abs(S[:,2]-S[:,1]) > .1)
true("07 strict away from z=x,y", (gap[far] > 0).all())

# ---- 08  four-variable complex identity
e1 = a+b+c+d; e2 = a*b+a*c+a*d+b*c+b*d+c*d; e3 = a*b*c+a*b*d+a*c*d+b*c*d; e4 = a*b*c*d
ident("08 (1-e2+e4)^2+(e1-e3)^2 = prod", (1-e2+e4)**2 + (e1-e3)**2 - (1+a**2)*(1+b**2)*(1+c**2)*(1+d**2))
ident("08 real part", sp.expand(sp.re(sp.expand((1+sp.I*a)*(1+sp.I*b)*(1+sp.I*c)*(1+sp.I*d)))) - (1-e2+e4))

# ---- T: c2trig-09  x^2+4xy-2y^2 on circle in [-3,2]
th = np.concatenate([rng.uniform(0, 2*pi, N), np.linspace(0, 2*pi, 10001)])
F9 = np.cos(th)**2 + 4*np.cos(th)*np.sin(th) - 2*np.sin(th)**2
true("09 range within [-3,2]", (F9 <= 2+1e-12).all() and (F9 >= -3-1e-12).all())
close("09 max 2", (4 + 8 - 2)/5, 2); close("09 min -3", (1 - 8 - 8)/5, -3)
close("09 max sampled", F9.max(), 2, 1e-6); close("09 min sampled", F9.min(), -3, 1e-6)
ident("09 double-angle form", (sp.cos(t)**2 + 4*sp.cos(t)*sp.sin(t) - 2*sp.sin(t)**2) - (-sp.Rational(1,2) + sp.Rational(3,2)*sp.cos(2*t) + 2*sp.sin(2*t)))
true("09 eigenvalues", np.allclose(sorted(np.linalg.eigvalsh(np.array([[1., 2.], [2., -2.]]))), [-3, 2]))
rho = rng.uniform(0, 1, N); G = rho**2 * F9[:N]
true("09 disc version", (G <= 2+1e-12).all() and (G >= -3-1e-12).all())

# ---- 10  x sqrt(1-y^2)+y sqrt(1-x^2) <= 1
U = rng.uniform(0, 1, (N, 2))
chk("10 <=1", lambda p, q: 1 - (p*np.sqrt(1-q*q) + q*np.sqrt(1-p*p)), U)
tt = rng.uniform(0, pi/2, 1000)
true("10 equality on circle", np.allclose(np.cos(tt)*np.sqrt(1-np.sin(tt)**2) + np.sin(tt)*np.sqrt(1-np.cos(tt)**2), 1))

# ---- 11  right triangle c^3/sqrt2 <= a^3+b^3 < c^3
th = rng.uniform(1e-6, pi/2-1e-6, N)
g = np.cos(th)**3 + np.sin(th)**3
true("11 a^3+b^3<c^3", (g < 1).all()); true("11 >= 1/sqrt2", (g >= 1/math.sqrt(2) - 1e-12).all())
close("11 equality at pi/4", 2*(1/math.sqrt(2))**3, 1/math.sqrt(2))
ident("11 cos^3+sin^3 = t(3-t^2)/2", (sp.cos(x)**3 + sp.sin(x)**3) - ((sp.cos(x)+sp.sin(x))*(3-(sp.cos(x)+sp.sin(x))**2)/2))
for k in [0.5, 1, 1.5, 2.5, 3, 5]:
    h = np.cos(th)**k + np.sin(th)**k
    true(f"11 exponent {k}", (h > 1).all() if k < 2 else (h < 1).all())

# ---- 12  Chebyshev recursion
def P(n, s):
    p0, p1 = np.ones_like(s), s
    if n == 0: return p0
    for _ in range(n-1): p0, p1 = p1, 2*s*p1 - p0
    return p1
s_in = np.linspace(-1, 1, 20001); s_out = np.concatenate([np.linspace(1.0001, 3, 2000), -np.linspace(1.0001, 3, 2000)])
true("12 |P_n|<=1 on [-1,1], n<=30", all((np.abs(P(n, s_in)) <= 1 + 1e-9).all() for n in range(31)))
true("12 |P_n|>1 outside, 1<=n<=30", all((np.abs(P(n, s_out)) > 1).all() for n in range(1, 31)))
true("12 P_n(cos) = cos n", all(np.allclose(P(n, np.cos(th[:500])), np.cos(n*th[:500])) for n in range(12)))
ident("12 cos recursion", sp.expand_trig(sp.cos(4*t) + sp.cos(2*t) - 2*sp.cos(t)*sp.cos(3*t)))
ident("12 cosh recursion", sp.expand((sp.cosh(4*t) + sp.cosh(2*t) - 2*sp.cosh(t)*sp.cosh(3*t)).rewrite(sp.exp)))

# ---- T: c2trig-13  sum sin <= 3sqrt3/2 via half-angle tangents
H = halftan(); hx, hy, hz = H.T
true("13 q=1 on samples", np.allclose(hx*hy + hy*hz + hz*hx, 1))
ident("13 1+x^2=(x+y)(x+z) when q=1", (1 + x**2) - (x+y)*(x+z) + (x*y+y*z+z*x - 1))
pp, qq, rr = sp.symbols('p q r')
ident("13 sum x(y+z) = 2q", x*(y+z) + y*(z+x) + z*(x+y) - 2*(x*y+y*z+z*x))
ident("13 prod(x+y) = pq - r", (x+y)*(y+z)*(z+x) - ((x+y+z)*(x*y+y*z+z*x) - x*y*z))
chk("13 p - r >= 8/(3sqrt3)", lambda p, q, r: (p+q+r) - p*q*r - 8/(3*math.sqrt(3)), H)
chk("13 lemma prod(x+y) >= 8/9 pq", lambda p, q, r: (p+q)*(q+r)*(r+p) - 8/9*(p+q+r)*(p*q+q*r+r*p), pos3())
chk("13 sum sin A <= 3sqrt3/2", lambda A, B, C: 3*math.sqrt(3)/2 - np.sin(A) - np.sin(B) - np.sin(C), TR)
true("13 sum sin = 4/(p-r)", np.allclose(np.sin(TR).sum(1), 4/(H.sum(1) - H.prod(1))))
true("13 sum cos = 4p/(p-r) - 3", np.allclose(np.cos(TR).sum(1), 4*H.sum(1)/(H.sum(1) - H.prod(1)) - 3))

# ---- 14  sum tan^2(A/2) >= 1
chk("14", lambda p, q, r: p*p + q*q + r*r - 1, H)
# ---- 15  prod(1+cos A) <= 27/8
chk("15", lambda A, B, C: 27/8 - (1+np.cos(A))*(1+np.cos(B))*(1+np.cos(C)), TR)
true("15 = 8/(p-r)^2", np.allclose(np.prod(1+np.cos(TR), 1), 8/(H.sum(1) - H.prod(1))**2))
close("15 equality", 1.5**3, 27/8)

# ---- 16  ab+bc+ca=3: sum a/(a^2+3) <= 3/4
Q = pos3(); Q = Q * np.sqrt(3/(Q[:,0]*Q[:,1] + Q[:,1]*Q[:,2] + Q[:,2]*Q[:,0]))[:, None]
chk("16", lambda p, q, r: 0.75 - sum(s/(s*s+3) for s in (p, q, r)), Q)
ident("16 a^2+q factor", (a**2 + a*b+b*c+c*a) - (a+b)*(a+c))
chk("16 abc<=1 when q=3", lambda p, q, r: 1 - p*q*r, Q)
close("16 equality", 3*(1/4), 0.75)

# ---- 17  decoy: sum 2x/(1-x^2) >= 3sqrt3 under q=1
xv, zv = 2 - math.sqrt(3), math.sqrt(3)
close("17 q=1 for counterexample", xv*xv + 2*xv*zv, 1)
cx = 2*(2*xv/(1-xv*xv)) + 2*zv/(1-zv*zv)
close("17 counterexample value -1/sqrt3", cx, -1/math.sqrt(3)); true("17 below 3sqrt3", cx < 3*math.sqrt(3))
ident("17 tan A = 2x/(1-x^2)", sp.expand_trig(sp.tan(2*t)) - 2*sp.tan(t)/(1-sp.tan(t)**2))
Hacute = np.tan(AC/2)
chk("17 true when x,y,z<1", lambda p, q, r: sum(2*s/(1-s*s) for s in (p, q, r)) - 3*math.sqrt(3), Hacute)
obt = H[(H > 1).any(1) & (np.abs(H-1) > 1e-6).all(1)]
true("17 negative when obtuse", (sum(2*obt[:, i]/(1-obt[:, i]**2) for i in range(3)) < 0).all())

# ---- 18  identity = 2
Cc = np.cos(AC); c1, c2, c3 = Cc.T
true("18 constraint", np.allclose((Cc**2).sum(1) + 2*Cc.prod(1), 1))
val = c1/np.sqrt((1-c2**2)*(1-c3**2)) + c2/np.sqrt((1-c3**2)*(1-c1**2)) + c3/np.sqrt((1-c1**2)*(1-c2**2))
true("18 always 2", np.allclose(val, 2))
T18 = TR[(TR > 1e-2).all(1) & (np.abs(TR - pi/2) > 1e-2).all(1)]
ct = 1/np.tan(T18)
true("18 sum cotcot = 1", np.allclose(ct[:,0]*ct[:,1] + ct[:,1]*ct[:,2] + ct[:,2]*ct[:,0], 1))

# ---- 19  range (-1,2]
f19 = lambda s: (s + math.sqrt(3))/np.sqrt(1+s*s)
chk("19 <=2", lambda s: 2 - f19(s), R1); chk("19 > -1", lambda s: f19(s) + 1, R1, tol=0)
true("19 strictly > -1", (f19(R1.ravel()) > -1).all())
close("19 max at 1/sqrt3", f19(1/math.sqrt(3)), 2)
close("19 limit -1", f19(-1e8), -1, 1e-6)

# ---- 20  reals with x+y+z=xyz
close("20 counterexample constraint", 1 - 2 + 1/3, 1*(-2)*(1/3))
s20 = 1/math.sqrt(2) + 1/math.sqrt(5) + 3/math.sqrt(10)
true("20 counterexample > 2", s20 > 2); close("20 q of counterexample", 1*(-2) + (-2)/3 + 1/3, -7/3)
ident("20 sin(a+b+c) expansion", sp.expand_trig(sp.sin(u+v+w)) - sp.cos(u)*sp.cos(v)*sp.cos(w)*(sp.tan(u)+sp.tan(v)+sp.tan(w)-sp.tan(u)*sp.tan(v)*sp.tan(w)))
ident("20 cos(a+b+c) expansion", sp.simplify(sp.expand_trig(sp.cos(u+v+w)) - sp.cos(u)*sp.cos(v)*sp.cos(w)*(1-(sp.tan(u)*sp.tan(v)+sp.tan(v)*sp.tan(w)+sp.tan(w)*sp.tan(u)))))
# random real solutions: angles al,be, ga = k*pi - al - be in (-pi/2,pi/2)
al, be = rng.uniform(-pi/2, pi/2, (2, 4*N))
rows = []
for k in (-1, 0, 1):
    ga = k*pi - al - be; mk = (np.abs(ga) < pi/2 - 1e-9) & (np.abs(al) < pi/2 - 1e-9) & (np.abs(be) < pi/2 - 1e-9)
    rows.append(np.column_stack([np.tan(al[mk]), np.tan(be[mk]), np.tan(ga[mk])]))
RS = np.vstack(rows); RS = RS[np.all(np.abs(RS) < 1e6, 1)]
rx, ry, rz = RS.T
true("20 samples satisfy constraint", np.allclose(rx+ry+rz, rx*ry*rz, rtol=1e-6, atol=1e-6))
Sm = (1/np.sqrt(1+RS**2)).sum(1); qv = rx*ry + ry*rz + rz*rx
true("20 (b) bound when q>1", (Sm[qv > 1] <= 1.5 + 1e-9).all())
true("20 (a) bound fails for some q<1", (Sm[qv < 1] > 1.5).any())
true("20 (c) max 3", (Sm <= 3 + 1e-12).all()); close("20 (c) at 0", 3, 3)
true("20 q never 1", (np.abs(qv - 1) > 1e-9).all())

finish()
