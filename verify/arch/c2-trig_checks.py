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

# ======== Olympiad problems (c2trig-o*) ========
# o1 Baltic Way 2005: acute, sum sin = 1 => sum tan^2 >= 3/8
S1 = norm_sum(pos3(), 1.0); S1 = S1[(S1 < 1).all(1)]
chk("o1 BW2005 sum tan^2 >= 3/8", lambda p, q, r: sum(s*s/(1-s*s) for s in (p, q, r)) - 3/8, S1)
close("o1 equality sin=1/3", 3*(1/9)/(8/9), 3/8)
ident("o1 tangent line factor", (x**2 - (sp.Rational(1, 8) + sp.Rational(27, 32)*(x - sp.Rational(1, 3)))*(1-x**2)) - (3*x - 1)**2*(3*x + 5)/32)
# o2 China Second Round 2006: |(a+cos t)+(2a-sin t)i| >= 2 for all t iff |a| >= 3/sqrt5
ident("o2 modulus", sp.expand((a+sp.cos(t))**2 + (2*a-sp.sin(t))**2 - (5*a**2 + 1 + 2*a*(sp.cos(t) - 2*sp.sin(t)))))
th = np.linspace(0, 2*pi, 20001)
def minmod(av): return np.min(np.hypot(av+np.cos(th), 2*av-np.sin(th)))
a0 = 3/math.sqrt(5)
close("o2 boundary a=3/sqrt5", minmod(a0), 2, 1e-6)
true("o2 a slightly smaller fails", minmod(a0 - 1e-3) < 2 and minmod(-a0 + 1e-3) < 2)
true("o2 a larger works", minmod(a0 + 1e-3) >= 2 and minmod(-a0 - 1e-3) >= 2 and minmod(5) >= 2)
# o3 Moldova 2002: E = ((1+x)^8+16x^4)/(1+x^2)^4 in [1/8, 17]
E3 = lambda p: ((1+p)**8 + 16*p**4)/(1+p*p)**4
X3 = R1
chk("o3 E >= 1/8", lambda p: E3(p) - 1/8, X3); chk("o3 E <= 17", lambda p: 17 - E3(p), X3)
close("o3 max at x=1", E3(1.0), 17); close("o3 min at sqrt3-2", E3(math.sqrt(3)-2), 1/8); close("o3 min at -2-sqrt3", E3(-2-math.sqrt(3)), 1/8)
T3 = rng.uniform(-pi/2+1e-3, pi/2-1e-3, N)
true("o3 sec form", np.allclose(E3(np.tan(T3)), (1+np.sin(2*T3))**4 + np.sin(2*T3)**4))
ident("o3 f'(s)", sp.diff((1+u)**4 + u**4, u) - 4*((1+u)**3 + u**3))
# o4 Iran 3rd round 2006: right triangle, best k = (3sqrt2-4)/2
k4 = (3*math.sqrt(2)-4)/2
tt = rng.uniform(0, pi/2, N)
chk("o4 a^3+b^3+c^3 >= k (a+b+c)^3", lambda q: np.cos(q)**3 + np.sin(q)**3 + 1 - k4*(np.cos(q)+np.sin(q)+1)**3, tt[:, None])
close("o4 isosceles equality", (2*(1/math.sqrt(2))**3 + 1)/(math.sqrt(2)+1)**3, k4)
ident("o4 reduction", sp.factor((-u**3 + 3*u + 2)/(2*(u+1)**3)) - (2-u)/(2*(u+1)))
# o5 China South East 2004: sqrt2(2a+3)cos(t-pi/4) + 6/(sin t+cos t) - 2 sin 2t < 3a+6 for all t in [0,pi/2] iff a>3
def g5(av, q): return math.sqrt(2)*(2*av+3)*np.cos(q-pi/4) + 6/(np.sin(q)+np.cos(q)) - 2*np.sin(2*q) - 3*av - 6
T5 = np.linspace(0, pi/2, 20001)
true("o5 a=3.001 works", (g5(3.001, T5) < 0).all()); true("o5 a=3 fails at t=0", abs(g5(3, 0.0)) < 1e-12)
true("o5 a=2.99 fails", (g5(2.99, T5) >= 0).any())
ident("o5 reduction", sp.factor((2*u**2 - 3*u + 4 - 6/u)/(2*u - 3)) - (u + 2/u))
# o6 Vietnam 1990: x_{n+1} = (sqrt(3-3x_n^2) - x_n)/2, all positive iff 0<a<sqrt3/2; periodic
def seq6(a0, n=12):
    s = [a0]
    for _ in range(n): s.append((math.sqrt(max(0.0, 3-3*s[-1]**2)) - s[-1])/2)
    return s
ok6 = True
for a0 in np.linspace(-0.999, 0.999, 4001):
    s = seq6(a0); allpos = min(s) > 0
    ok6 &= (allpos == (0 < a0 < math.sqrt(3)/2 - 1e-12)) or abs(a0 - math.sqrt(3)/2) < 1e-3
    ok6 &= all(abs(s[i+2] - s[i]) < 1e-9 for i in range(1, 10))
    if a0 >= -0.5: ok6 &= abs(s[2] - s[0]) < 1e-9
true("o6 positivity iff 0<a<sqrt3/2, period 2", ok6)
ident("o6 cos(t-2pi/3)", sp.expand_trig(sp.cos(t - 2*sp.pi/3)) - (sp.sqrt(3)*sp.sin(t) - sp.cos(t))/2)
# o7 Russia 2000: sin^n 2x + (sin^n x - cos^n x)^2 <= 1
X7 = rng.uniform(-10, 10, N)
for n in range(1, 9):
    chk(f"o7 Russia2000 n={n}", lambda q: 1 - np.sin(2*q)**n - (np.sin(q)**n - np.cos(q)**n)**2, X7[:, None])
close("o7 n=3 equality sin2x=1", np.sin(pi/2)**3 + 0, 1)
# o8 Hong Kong 1994: xy+yz+zx=1 => sum x(1-y^2)(1-z^2) = 4xyz <= 4sqrt3/9
H = halftan()
chk("o8 HK1994", lambda p, q, r: 4*math.sqrt(3)/9 - (p*(1-q*q)*(1-r*r) + q*(1-r*r)*(1-p*p) + r*(1-p*p)*(1-q*q)), H)
ident("o8 identity at q=1", sp.expand((x*(1-y**2)*(1-z**2) + y*(1-z**2)*(1-x**2) + z*(1-x**2)*(1-y**2) - 4*x*y*z).subs(z, (1-x*y)/(x+y)) * (x+y)**3))
close("o8 equality", 4/math.sqrt(27), 4*math.sqrt(3)/9)
# o9 Mediterranean 2004: ab+bc+ca+2abc=1 => 2(a+b+c)+1 >= 32abc ; a = cosB cosC / cosA
U9 = np.cos(AC); u9, v9, w9 = U9.T
A9 = np.column_stack([v9*w9/u9, w9*u9/v9, u9*v9/w9])
true("o9 constraint", np.allclose(A9[:, 0]*A9[:, 1] + A9[:, 1]*A9[:, 2] + A9[:, 2]*A9[:, 0] + 2*A9.prod(1), 1))
chk("o9 Med2004", lambda p, q, r: 2*(p+q+r) + 1 - 32*p*q*r, A9)
chk("o9 a+b+c >= 3/2", lambda p, q, r: p+q+r - 1.5, A9); chk("o9 abc <= 1/8", lambda p, q, r: 1/8 - p*q*r, A9)
chk("o9 sum cos^2 >= 3/4", lambda p, q, r: p*p+q*q+r*r - 0.75, U9)
ident("o9 cos identity", sp.expand(sp.expand_trig(sp.cos(a)**2 + sp.cos(b)**2 + sp.cos(sp.pi-a-b)**2 + 2*sp.cos(a)*sp.cos(b)*sp.cos(sp.pi-a-b) - 1)))
# o10 China TST 2003: x+y+z=xyz => sum x^7(yz-1) >= 162 sqrt3
X10 = tanacute()
chk("o10 ChinaTST2003", lambda p, q, r: p**7*(q*r-1) + q**7*(r*p-1) + r**7*(p*q-1) - 162*math.sqrt(3), X10)
ident("o10 yz-1=(y+z)/x", ((x*y*z)/(x) - 1 - (y+z)/x).subs(x, (y+z)/(y*z-1)))
close("o10 equality", 3*math.sqrt(3)**7*(3-1), 162*math.sqrt(3))
# o11 Vietnam 2003: f(cot x)=cos2x+sin2x, g=f(x)f(1-x) on [-1,1]: max 1/25, min 4-sqrt34
f11 = lambda s: (s*s + 2*s - 1)/(s*s + 1)
ident("o11 f(cot)", sp.simplify(((sp.cot(t)**2 + 2*sp.cot(t) - 1)/(sp.cot(t)**2 + 1)) - (sp.cos(2*t) + sp.sin(2*t))))
xs11 = np.linspace(-1, 1, 400001); g11 = f11(xs11)*f11(1-xs11)
close("o11 max", g11.max(), 1/25, 1e-8); close("o11 min", g11.min(), 4-math.sqrt(34), 1e-8)
ident("o11 g in p=x(1-x)", sp.simplify((x**2+2*x-1)*((1-x)**2+2*(1-x)-1)/((x**2+1)*((1-x)**2+1)) - ((u**2+8*u-2)/(u**2-2*u+2)).subs(u, x*(1-x))))
ident("o11 h'", sp.factor(sp.diff((u**2+8*u-2)/(u**2-2*u+2), u)*(u**2-2*u+2)**2) + 2*(5*u**2-4*u-6))
# o13 ISL 2016 A1: min(ab,bc,ca)>1 => cbrt(prod(a^2+1)) <= ((a+b+c)/3)^2 + 1
P12 = pos3(); P12 = P12[(P12[:, 0]*P12[:, 1] > 1) & (P12[:, 1]*P12[:, 2] > 1) & (P12[:, 2]*P12[:, 0] > 1)]
chk("o13 ISL2016A1", lambda p, q, r: ((p+q+r)/3)**2 + 1 - np.cbrt((p*p+1)*(q*q+1)*(r*r+1)), P12)
ident("o13 (1+a^2)(1+b^2)", (1+a**2)*(1+b**2) - ((a+b)**2 + (a*b-1)**2))
ident("o13 lemma", (((a+b)/2)**2 + 1)**2 - (1+a**2)*(1+b**2) - ((((a+b)/2)**2 - 1)**2 - (a*b-1)**2))
Q12 = pos(2); Q12 = Q12[Q12[:, 0]*Q12[:, 1] > 1]
chk("o13 lemma numeric", lambda p, q: (((p+q)/2)**2 + 1)**2 - (1+p*p)*(1+q*q), Q12)
# o12 Mediterranean 2012: acute triangle, (1/3) sum tan^2A/(tanB tanC) + 3 (1/sum tan)^(2/3) >= 2
X13 = tanacute()
chk("o12 Med2012", lambda p, q, r: (p*p/(q*r) + q*q/(r*p) + r*r/(p*q))/3 + 3*(1/(p+q+r))**(2/3) - 2, X13)
chk("o12 u^3/27+3/u>=2 for u>=3", lambda s: s**3/27 + 3/s - 2, rng.uniform(3, 50, (N, 1)))

finish()
