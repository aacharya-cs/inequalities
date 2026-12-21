import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section "The Isoperimetric Theme" (c3-iso).
M = 200_000
def heron(a, b, c):
    s = (a + b + c) / 2; return np.sqrt(np.maximum(s*(s-a)*(s-b)*(s-c), 0))
def chkv(name, v, tol=1e-9):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    true(name, v.min() >= -tol * max(1.0, np.abs(v).max() * 1e-7), f"min={v.min():.3e}")
T = triangles(M); a, b, c = T.T; s = (a + b + c) / 2; D = heron(a, b, c)
A = np.arccos(np.clip((b*b + c*c - a*a) / (2*b*c), -1, 1))
x = s - a
# ---- T01: perimeter 2s, angle A: Delta = s(s-a)tan(A/2) <= s^2 tan(A/2)(1-sin(A/2))/(1+sin(A/2))
true("T01 Delta = s(s-a)tan(A/2)", np.allclose(D, s*x*np.tan(A/2), rtol=1e-6, atol=1e-9*s*s))
f = lambda A, s: s*s*np.tan(A/2)*(1 - np.sin(A/2))/(1 + np.sin(A/2))
chkv("T01 bound", f(A, s) - D)
chkv("T01 a >= (b+c) sin(A/2)", a - (b + c)*np.sin(A/2))
for Ad in [30, 60, 90, 120, 150]:
    Ar = math.radians(Ad); bb = 1.0; aa = 2*math.sin(Ar/2)   # isosceles b=c=1
    ss = (aa + 2)/2; close(f"T01 attained isosceles A={Ad}", heron(aa, 1.0, 1.0), f(Ar, ss))
close("T01 A=60 gives s^2/(3sqrt3)", f(math.pi/3, 1.0), 1/(3*math.sqrt(3)))
# ---- T02: right triangles of perimeter 2: area <= 3-2sqrt2
X = pos(2, M); l1, l2 = X.T; per = l1 + l2 + np.hypot(l1, l2); l1, l2 = 2*l1/per, 2*l2/per
chkv("T02 right triangle", 3 - 2*math.sqrt(2) - l1*l2/2)
close("T02 isosceles right attains", (2 - math.sqrt(2))**2/2, 3 - 2*math.sqrt(2))
close("T02 = T01 at A=90", f(math.pi/2, 1.0), 3 - 2*math.sqrt(2))
# ---- T03: contact triangle area = r^2 s/(2R) <= s^2/(12 sqrt3)
R = a*b*c/(4*D); r = D/s
Bb = np.arccos(np.clip((c*c + a*a - b*b)/(2*c*a), -1, 1)); Cc = math.pi - A - Bb
contact = 0.5*r*r*(np.sin(math.pi - A) + np.sin(math.pi - Bb) + np.sin(math.pi - Cc))
true("T03 contact area = r^2 s/(2R)", np.allclose(contact, r*r*s/(2*R), rtol=1e-6))
chkv("T03 bound", s*s/(12*math.sqrt(3)) - contact)
close("T03 equilateral", (lambda r_, s_, R_: r_*r_*s_/(2*R_))(1/(2*math.sqrt(3)), 1.5, 1/math.sqrt(3)), 1.5**2/(12*math.sqrt(3)))
# ---- quadrilaterals with given sides: area as function of the angle beta between p and q
def quad_area(p, q, t, u, beta):
    e2 = p*p + q*q - 2*p*q*np.cos(beta); cd = (t*t + u*u - e2)/(2*t*u); ok = np.abs(cd) <= 1
    return np.where(ok, 0.5*p*q*np.sin(beta) + 0.5*t*u*np.sin(np.arccos(np.clip(cd, -1, 1))), np.nan)
grid = np.linspace(0, math.pi, 200001)
def brahma(p, q, t, u):
    sg = (p + q + t + u)/2; return math.sqrt((sg-p)*(sg-q)*(sg-t)*(sg-u))
# ---- T04: three sides 1: K <= 3sqrt3/4, u=2
U = rng.uniform(0, 3, M); chkv("T04 (1+u)^3(3-u) <= 27", 27 - (1 + U)**3*(3 - U))
close("T04 weighted AM-GM at u=2", (1 + 2)**3*(3 - 2), 27)
best = max(np.nanmax(quad_area(1, 1, 1, uu, grid)) for uu in np.linspace(0.01, 2.99, 300))
chkv("T04 sampled shapes <= 3sqrt3/4", 3*math.sqrt(3)/4 - best)
close("T04 max at u=2", np.nanmax(quad_area(1, 1, 1, 2, grid)), 3*math.sqrt(3)/4, 1e-6)
close("T04 Brahmagupta u=2", brahma(1, 1, 1, 2), 3*math.sqrt(3)/4)
# ---- T05: sides 1,2,3,4 any order: max 2 sqrt6
import itertools
for perm in sorted(set(itertools.permutations([1, 2, 3, 4]))):
    close(f"T05 max order {perm}", np.nanmax(quad_area(*perm, grid)), 2*math.sqrt(6), 1e-6)
# ---- T06: wall + fences p+q+t=3: K <= 3sqrt3/4
W = pos(3, M); W = norm_sum(W, 3); Uu = rng.uniform(0, 3, M)
p, q, t = W.T; sg = (3 + Uu)/2
val = (sg-p)*(sg-q)*(sg-t)*(sg-Uu)
mask = (sg - p > 0) & (sg - q > 0) & (sg - t > 0) & (sg - Uu > 0)
chkv("T06 Brahmagupta bound <= 27/16", 27/16 - val[mask])
chkv("T06 AM-GM step", (sg - 1)**3 - (sg-p)*(sg-q)*(sg-t))
# ---- T07: perimeter L=2sigma, side u fixed: K^2 <= ((sigma+u)/3)^3 (sigma-u); max over u at sigma/2
Sg = 2.0; Uv = rng.uniform(0, Sg, M); Wv = pos(3, M); Wv = Wv/Wv.sum(1, keepdims=True)*(2*Sg - Uv)[:, None]
p, q, t = Wv.T; val = (Sg-p)*(Sg-q)*(Sg-t)*(Sg-Uv); mk = (Sg - p > 0) & (Sg - q > 0) & (Sg - t > 0)
chkv("T07 bound", (((Sg + Uv)/3)**3*(Sg - Uv))[mk] - val[mk])
uu = np.linspace(0, Sg, 200001); g = ((Sg + uu)/3)**3*(Sg - uu)
close("T07 argmax u = sigma/2", uu[np.argmax(g)], Sg/2, 1e-4); close("T07 max = (sigma/2)^4 (square)", g.max(), (Sg/2)**4)
# ---- T08: quadrilateral of area 1: perimeter >= 4, e+f >= 2sqrt2; kite with equal perpendicular diagonals
def rand_convex(n=M):
    th = np.sort(rng.uniform(0, 2*math.pi, (n, 4)), axis=1); rr = np.exp(rng.uniform(-1.5, 1.5, (n, 4)))
    P = rr*np.exp(1j*th)
    cr = np.stack([((P[:, (i+1)%4]-P[:, i]).conj()*(P[:, (i+2)%4]-P[:, (i+1)%4])).imag for i in range(4)], 1)
    return P[(cr > 0).all(1)]
Q = rand_convex(); K = 0.5*np.abs(sum((Q[:, i].conj()*Q[:, (i+1)%4]).imag for i in range(4)))
L = sum(np.abs(Q[:, (i+1)%4] - Q[:, i]) for i in range(4)); e = np.abs(Q[:, 2]-Q[:, 0]); f_ = np.abs(Q[:, 3]-Q[:, 1])
chkv("T08 L^2 >= 16K", L*L - 16*K); chkv("T08 (e+f)^2 >= 8K", (e + f_)**2 - 8*K)
s2 = math.sqrt(2); kite = np.array([-0.3*s2, -0.5*s2*1j, 0.7*s2, 0.5*s2*1j])  # diagonals on the axes, lengths sqrt2
Kk = 0.5*abs(sum((kite[i].conjugate()*kite[(i+1)%4]).imag for i in range(4)))
close("T08 kite area 1", Kk, 1); close("T08 kite e+f", abs(kite[2]-kite[0]) + abs(kite[3]-kite[1]), 2*s2)
Lk = sum(abs(kite[(i+1)%4]-kite[i]) for i in range(4)); true("T08 kite perimeter > 4", Lk > 4 + 1e-6, f"L={Lk:.4f}")
# ---- T09: triangle area 1: perimeter >= 2*3^(3/4)
chkv("T09", (2*s)**2/D - (2*3**0.75)**2)
close("T09 equilateral", 3*math.sqrt(4/math.sqrt(3)), 2*3**0.75)
# ---- T10: area Delta, angle A: a^2 >= 4 Delta tan(A/2)
chkv("T10", a*a - 4*D*np.tan(A/2))
close("T10 isosceles", (2*math.sin(0.6))**2, 4*heron(2*math.sin(0.6), 1, 1)*math.tan(0.6))
# ---- T11: inscribed n-gon: perimeter <= 2nR sin(pi/n), area <= (n/2)R^2 sin(2pi/n)
for n in [3, 4, 5, 6, 8]:
    th = np.sort(rng.uniform(0, 2*math.pi, (M//4, n)), axis=1)
    th[: M//40] = np.sort(np.concatenate([rng.uniform(0, 0.5, (M//40, n-1)), np.full((M//40, 1), 3.0)], 1), axis=1)
    Z = np.exp(1j*th); Zn = np.roll(Z, -1, axis=1)
    per = np.abs(Zn - Z).sum(1); area = 0.5*(Z.conj()*Zn).imag.sum(1)
    chkv(f"T11 n={n} perimeter", 2*n*math.sin(math.pi/n) - per)
    chkv(f"T11 n={n} area", n/2*math.sin(2*math.pi/n) - area)
    true(f"T11 n={n} area formula positive (convex)", area.min() > 0)
    true(f"T11 n={n} (n-1)sin(pi/(n-1)) <= n sin(2pi/n)", (n-1)*math.sin(math.pi/(n-1)) <= n*math.sin(2*math.pi/n))
# ---- T12: quadrilateral in circle R=1: L <= 4sqrt2, K <= 2
close("T12 4 sin(pi/4)*2", 2*4*math.sin(math.pi/4), 4*math.sqrt(2)); close("T12 area", 2*math.sin(math.pi/2), 2)
# ---- T13: hexagon in unit circle, AB=CD=EF=1: BC+DE+FA <= 3, area <= 3sqrt3/2
Ph = pos(3, M); Ph = norm_sum(Ph, math.pi)
chkv("T13 perimeter", 3 - 2*np.sin(Ph/2).sum(1)); chkv("T13 area", 3*math.sqrt(3)/2 - 0.5*(3*math.sin(math.pi/3) + np.sin(Ph).sum(1)))
true("T13 chord 1 <=> central angle pi/3 or 5pi/3", abs(2*math.sin(math.pi/6) - 1) < 1e-12 and abs(2*math.sin(5*math.pi/6) - 1) < 1e-12)
# ---- T14: n-gon in semicircle with diameter side
for n in [3, 4, 5, 7]:
    Ph = norm_sum(pos(n-1, M//4), math.pi)
    chkv(f"T14 n={n} area", 0.5*(n-1)*math.sin(math.pi/(n-1)) - 0.5*np.sin(Ph).sum(1))
    chkv(f"T14 n={n} perim", 2 + 2*(n-1)*math.sin(math.pi/(2*(n-1))) - (2 + 2*np.sin(Ph/2).sum(1)))
close("T14 n=4 gives 3sqrt3/4", 0.5*3*math.sin(math.pi/3), 3*math.sqrt(3)/4)
# ---- T15: tangential n-gon: A = r^2 sum tan(phi), sum phi = pi: A >= n r^2 tan(pi/n)
for n in [3, 4, 5, 6]:
    Ph = norm_sum(pos(n, M//4), math.pi); Ph = Ph[(Ph < math.pi/2).all(1)]
    Ar = np.tan(Ph).sum(1); chkv(f"T15 n={n}", Ar - n*math.tan(math.pi/n))
    Lr = 2*np.tan(Ph).sum(1); chkv(f"T15 n={n} L^2>=4n tan(pi/n) A", Lr**2 - 4*n*math.tan(math.pi/n)*Ar)
close("T15 n=3 gives 3sqrt3", 3*math.tan(math.pi/3), 3*math.sqrt(3))
# kite decomposition check: a tangential quadrilateral built from touch-point angles
phi = np.array([0.5, 0.9, 0.7, math.pi - 2.1]); ang = np.concatenate([[0], np.cumsum(2*phi)])[:4]
Tp = np.exp(1j*ang); Vt = [ (Tp[i] + Tp[(i+1)%4]) / (1 + math.cos(2*phi[i])) for i in range(4)]  # vertex = intersection of tangents
Vt = np.array(Vt); Kt = 0.5*abs(sum((Vt[i].conjugate()*Vt[(i+1)%4]).imag for i in range(4)))
close("T15 kite decomposition area = sum tan", Kt, np.tan(phi).sum())
# ---- T16 (decoy): inscribed quadrilateral, sum of squared sides < 9R^2, square gives 8R^2, sup 9R^2
xs, ys = sp.symbols('x y')
ident("T16 merge identity", sp.sin(xs+ys)**2 - sp.sin(xs)**2 - sp.sin(ys)**2 - 2*sp.sin(xs)*sp.sin(ys)*sp.cos(xs+ys))
th = np.sort(rng.uniform(0, 2*math.pi, (M, 4)), axis=1); Z = np.exp(1j*th)
S2 = (np.abs(np.roll(Z, -1, axis=1) - Z)**2).sum(1)
true("T16 all < 9", S2.max() < 9, f"max={S2.max():.6f}")
close("T16 square 8", 4*2, (np.abs(np.exp(1j*math.pi/2) - 1)**2)*4)
eps = 1e-4; Zc = np.exp(1j*np.array([0, eps, 2*math.pi/3, 4*math.pi/3]))
v = (np.abs(np.roll(Zc, -1) - Zc)**2).sum(); true("T16 near-triangle exceeds square", v > 8.99, f"{v:.6f}")
# ---- T17: triangles with an angle >= 90 and perimeter 2s: area <= (3-2sqrt2)s^2
mask = (A >= math.pi/2)
chkv("T17", (3 - 2*math.sqrt(2))*s[mask]**2 - D[mask])
uu = np.linspace(0.5, 0.9999, 100001); g = uu*np.sqrt(1 - uu)/(1 + uu)**1.5
true("T17 f decreasing for A>60", np.all(np.diff(g) < 0))
uu2 = np.linspace(0.01, 0.99, 5); 
true("T17 f in terms of u", np.allclose(uu2*np.sqrt(1-uu2)/(1+uu2)**1.5, np.tan(np.arcsin(uu2))*(1-uu2)/(1+uu2)))
# ---- T18 (decoy): perimeter 2s, sides <= 3s/4: Delta >= s^2/(4sqrt2)
mask = (a <= 0.75*s) & (b <= 0.75*s) & (c <= 0.75*s)
chkv("T18 min", D[mask] - s[mask]**2/(4*math.sqrt(2)))
close("T18 attained 3/4,3/4,1/2", heron(0.75, 0.75, 0.5), 1/(4*math.sqrt(2)))
true("T18 unconstrained inf 0", heron(1, 0.5, 0.5 + 1e-9) < 1e-4)
# ---- T19: pentagon with four unit sides: max area 1+sqrt2
Rr = 1/(2*math.sin(math.pi/8)); close("T19 area", 0.5*Rr*Rr*4*math.sin(math.pi/4), 1 + math.sqrt(2))
# random chains of four unit segments from A0=0, area of closed pentagon (shoelace, convex only)
ang = np.cumsum(rng.uniform(0, math.pi/2 + 0.6, (M, 4)), axis=1) - rng.uniform(0, 0.5, (M, 1))
V = np.concatenate([np.zeros((M, 1)), np.cumsum(np.exp(1j*ang), axis=1)], 1)
cr = np.stack([((V[:, (i+1)%5]-V[:, i]).conj()*(V[:, (i+2)%5]-V[:, (i+1)%5])).imag for i in range(5)], 1)
conv = (cr > 0).all(1)
ar = 0.5*np.abs(sum((V[:, i].conj()*V[:, (i+1)%5]).imag for i in range(5)))[conv]
true("T19 sampled convex pentagons <= 1+sqrt2", conv.sum() > 1000 and ar.max() <= 1 + math.sqrt(2) + 1e-12, f"{conv.sum()} samples, max {ar.max():.5f}")
close("T19 regular octagon side 1 area", 64/(32*math.tan(math.pi/8)), 2*(1 + math.sqrt(2)))
mt = np.array([m*math.tan(math.pi/m) for m in range(3, 60)]); true("T19 m tan(pi/m) decreasing", np.all(np.diff(mt) < 0))
close("T19 2/(sqrt2-1)", 2/(math.sqrt(2) - 1), 2*(1 + math.sqrt(2)))
finish()
