import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section "Two Triangles, One Inscribed in the Other" (c3-inscribed). Points are rows (x, y).
M = 60_000
def nrm(V): return np.linalg.norm(V, axis=-1)
def chkv(name, v, tol=1e-9):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; sc = max(1.0, np.abs(v).max()*1e-7)
    true(name, v.min() >= -tol*sc, f"min={v.min():.3e}")
def coords(T):
    a, b, c = T.T; cosA = (b*b + c*c - a*a)/(2*b*c); sinA = np.sqrt(np.clip(1 - cosA**2, 0, 1))
    A = np.zeros((len(a), 2)); B = np.column_stack([c, 0*c]); C = np.column_stack([b*cosA, b*sinA])
    s = (a + b + c)/2; D = np.sqrt(s*(s-a)*(s-b)*(s-c)); r = D/s; R = a*b*c/(4*D)
    return a, b, c, A, B, C, s, D, r, R
def area(P, Q, S): return 0.5*np.abs((Q - P)[:, 0]*(S - P)[:, 1] - (Q - P)[:, 1]*(S - P)[:, 0])
def foot(P, U, W):
    d = W - U; t = ((P - U)*d).sum(1)/(d*d).sum(1); return U + t[:, None]*d
def dline(P, U, W): return nrm(P - foot(P, U, W))
def tri_sample(n):
    T = triangles(n); Q = pos3(n//4); Q[:, 0] *= 1e-4
    T2 = np.column_stack([Q[:, 1] + Q[:, 2], Q[:, 2] + Q[:, 0], Q[:, 0] + Q[:, 1]])
    return np.vstack([T, T2, [[1, 1, 1], [3, 4, 5], [2, 2, 3]]])
def interior(A, B, C):
    w = rng.dirichlet([1, 1, 1], len(A)); w[:len(A)//10] = rng.dirichlet([0.05, 0.05, 0.05], len(A)//10)
    return w[:, :1]*A + w[:, 1:2]*B + w[:, 2:3]*C, w
T = tri_sample(M); a, b, c, A, B, C, s, Dl, r, R = coords(T)

# ---- T01 angle theta<90: PQ+QR+RP >= 2 d sin theta, equality at the crossing points
n = M; th = rng.uniform(0.01, math.pi/2 - 1e-3, n); ph = th*rng.uniform(0.001, 0.999, n); dd = np.exp(rng.uniform(-2, 2, n))
P = dd[:, None]*np.column_stack([np.cos(ph), np.sin(ph)]); ux = np.column_stack([np.cos(th), np.sin(th)])
Q = np.column_stack([np.exp(rng.uniform(-4, 3, n)), 0*th]); Rr_ = np.exp(rng.uniform(-4, 3, n))[:, None]*ux
per = nrm(P - Q) + nrm(Q - Rr_) + nrm(Rr_ - P)
chkv("T01 perimeter >= 2d sin theta", per - 2*dd*np.sin(th))
P1 = P*np.array([1, -1]); P2 = dd[:, None]*np.column_stack([np.cos(2*th - ph), np.sin(2*th - ph)])
lam = -P1[:, 1]/(P2[:, 1] - P1[:, 1]); Q0 = P1 + lam[:, None]*(P2 - P1)
# R0 on ray: solve P1 + l (P2-P1) = rho ux
det = (P2 - P1)[:, 0]*(-ux[:, 1]) - (P2 - P1)[:, 1]*(-ux[:, 0])
l = ((-P1[:, 0])*(-ux[:, 1]) - (-P1[:, 1])*(-ux[:, 0]))/det; rho = ((P2 - P1)[:, 0]*(-P1[:, 1]) - (P2 - P1)[:, 1]*(-P1[:, 0]))/det
R0 = rho[:, None]*ux
true("T01 crossing points on the rays", (Q0[:, 0] > 0).all() and (rho > 0).all() and ((lam > 0) & (lam < l) & (l < 1)).all())
per0 = nrm(P - Q0) + nrm(Q0 - R0) + nrm(R0 - P)
close("T01 equality attained (max rel err)", np.abs(per0/(2*dd*np.sin(th)) - 1).max(), 0)
close("T01 figure: 2d sin50", 2*3*math.sin(math.radians(50)), 4.596266658713868)
# theta >= 90: bound 2d, perimeter > 2d
th2 = rng.uniform(math.pi/2, math.pi - 1e-3, n); ph2 = th2*rng.uniform(0.001, 0.999, n)
P = dd[:, None]*np.column_stack([np.cos(ph2), np.sin(ph2)]); ux2 = np.column_stack([np.cos(th2), np.sin(th2)])
per2 = nrm(P - Q) + nrm(Q - Rr_*0 - np.exp(rng.uniform(-4, 3, n))[:, None]*ux2) + 0
Rq = np.exp(rng.uniform(-8, 3, n))[:, None]*ux2; Qq = np.column_stack([np.exp(rng.uniform(-8, 3, n)), 0*th2])
per2 = nrm(P - Qq) + nrm(Qq - Rq) + nrm(Rq - P)
chkv("T01 variation theta>=90: perimeter >= 2d", per2 - 2*dd)
Qe = np.column_stack([1e-7 + 0*th2, 0*th2]); Re = 1e-7*ux2
close("T01 variation: Q,R->O gives 2d", (nrm(P - Qe) + nrm(Qe - Re) + nrm(Re - P) - 2*dd).max(), 0, tol=1e-5)

# ---- T02 rectangle
p, q = np.exp(rng.uniform(-2, 2, (2, n)))
k_, l_, m_, n_ = rng.uniform(0, 1, (4, n))
K = np.column_stack([k_*p, 0*p]); L = np.column_stack([p, l_*q]); Mm = np.column_stack([m_*p, q]); Nn = np.column_stack([0*p, n_*q])
perq = nrm(K - L) + nrm(L - Mm) + nrm(Mm - Nn) + nrm(Nn - K)
chkv("T02 perimeter >= 2 sqrt(p^2+q^2)", perq - 2*np.hypot(p, q))
# equality family: sides parallel to diagonals, starting at K=(k,0)
k0 = rng.uniform(0.01, 0.99, n)*p; L0 = np.column_stack([p, (p - k0)*q/p]); M0 = np.column_stack([p - k0, q]); N0 = np.column_stack([0*p, k0*q/p])
K0 = np.column_stack([k0, 0*p]); per0 = nrm(K0 - L0) + nrm(L0 - M0) + nrm(M0 - N0) + nrm(N0 - K0)
close("T02 equality family", np.abs(per0 - 2*np.hypot(p, q)).max(), 0)
# ---- T03
x = np.concatenate([rng.uniform(-50, 50, n), 1 + 1e-4*rng.standard_normal(1000)])
chkv("T03 sqrt(x^2+1)+sqrt((x-3)^2+4) >= 3sqrt2", np.sqrt(x*x + 1) + np.sqrt((x - 3)**2 + 4) - 3*math.sqrt(2))
close("T03 equality at x=1", math.sqrt(2) + math.sqrt(8), 3*math.sqrt(2))

# ---- T04 Lemoine: sum of squared pedal sides >= 12 Delta^2 / sum a^2, any point P
Pz = np.vstack([A, B, C]).reshape(3, -1, 2).mean(0) + rng.standard_normal((len(a), 2))*(a + b + c)[:, None]
def pedal(P):
    return foot(P, B, C), foot(P, C, A), foot(P, A, B)
D_, E_, F_ = pedal(Pz)
S = nrm(E_ - F_)**2 + nrm(F_ - D_)**2 + nrm(D_ - E_)**2; W = a*a + b*b + c*c
chkv("T04 pedal EF = PA sin A (any P)", 1e-7 - np.abs(nrm(E_ - F_) - nrm(Pz - A)*a/(2*R))/(1 + nrm(E_ - F_)))
chkv("T04 sum EF^2 >= 12 Delta^2 / W", S - 12*Dl**2/W)
Kp = (a[:, None]**2*A + b[:, None]**2*B + c[:, None]**2*C)/W[:, None]
D_, E_, F_ = pedal(Kp); SK = nrm(E_ - F_)**2 + nrm(F_ - D_)**2 + nrm(D_ - E_)**2
close("T04 equality at symmedian point", np.abs(SK*W/(12*Dl**2) - 1).max(), 0, tol=1e-4)
chkv("T04 identity sum = W PK^2/(4R^2) + 12D^2/W", 1e-5 - np.abs(S - (W*nrm(Pz - Kp)**2/(4*R*R) + 12*Dl**2/W))/S)
aa, bb, cc = sp.symbols('a b c', positive=True)
ident("T04 Lagrange pair sum", (bb**2*cc**2*aa**2 + cc**2*aa**2*bb**2 + aa**2*bb**2*cc**2) - 3*aa**2*bb**2*cc**2)

# ---- T05 contact triangle: EF = 2r cos(A/2), perimeter <= 3 sqrt3 r <= s
Ai = np.arccos(np.clip((b*b + c*c - a*a)/(2*b*c), -1, 1)); Bi = np.arccos(np.clip((c*c + a*a - b*b)/(2*c*a), -1, 1)); Ci = math.pi - Ai - Bi
I = (a[:, None]*A + b[:, None]*B + c[:, None]*C)/(a + b + c)[:, None]
D_, E_, F_ = pedal(I)
chkv("T05 EF = 2r cos(A/2)", 1e-7 - np.abs(nrm(E_ - F_) - 2*r*np.cos(Ai/2))/(r + 1e-300))
pc = nrm(E_ - F_) + nrm(F_ - D_) + nrm(D_ - E_)
chkv("T05 contact perimeter <= 3sqrt3 r", 3*math.sqrt(3)*r - pc); chkv("T05 3sqrt3 r <= s", s - 3*math.sqrt(3)*r)
# ---- T06 EF >= (pb+pc) cos(A/2); PA >= (pb+pc)/(2 sin(A/2)) for interior P
Pi, wts = interior(A, B, C)
D_, E_, F_ = pedal(Pi); pa_, pb_, pc_ = dline(Pi, B, C), dline(Pi, C, A), dline(Pi, A, B)
chkv("T06 EF >= (pb+pc)cos(A/2)", nrm(E_ - F_) - (pb_ + pc_)*np.cos(Ai/2))
chkv("T06 PA >= (pb+pc)/(2 sin(A/2))", nrm(Pi - A) - (pb_ + pc_)/(2*np.sin(Ai/2)))
chkv("T06 EF^2 formula", 1e-7 - np.abs(nrm(E_ - F_)**2 - (pb_**2 + pc_**2 + 2*pb_*pc_*np.cos(Ai)))/(1 + nrm(E_ - F_)**2))
Ah, pbs, pcs = sp.symbols('A p_b p_c', positive=True)
ident("T06 half-angle split", pbs**2 + pcs**2 + 2*pbs*pcs*sp.cos(Ah) - ((pbs + pcs)**2*sp.cos(Ah/2)**2 + (pbs - pcs)**2*sp.sin(Ah/2)**2))
close("T06 equality at I", np.abs(nrm(I - A) - 2*r/(2*np.sin(Ai/2))).max()/1, 0, tol=1e-6)

# ---- T07 cevian triangle area <= Delta/4 ; area formula
u, v, w = sp.symbols('u v w')
ident("T07 [DEF] formula", 1 - w*(1 - v) - u*(1 - w) - v*(1 - u) - (u*v*w + (1 - u)*(1 - v)*(1 - w)))
uu, vv, ww = rng.uniform(0, 1, (3, len(a)))
Dp = B + uu[:, None]*(C - B); Ep = C + vv[:, None]*(A - C); Fp = A + ww[:, None]*(B - A)
chkv("T07 numeric area formula", 1e-5 - np.abs(area(Dp, Ep, Fp)/Dl - (uu*vv*ww + (1 - uu)*(1 - vv)*(1 - ww))))
# cevians through interior P with barycentrics (al,be,ga): u = BD/BC = ga/(be+ga), v = CE/CA = al/(ga+al), w = AF/AB = be/(al+be)
al, be, ga = wts.T; okw = (wts > 1e-9).all(1); al, be, ga = al[okw], be[okw], ga[okw]
uc, vc, wc = ga/(be + ga), al/(ga + al), be/(al + be)
true("T07 Ceva for cevians through P", np.abs(uc*vc*wc - (1 - uc)*(1 - vc)*(1 - wc)).max() < 1e-12)
A7, B7, C7, P7 = A[okw], B[okw], C[okw], Pi[okw]
Dp = B7 + uc[:, None]*(C7 - B7); Ep = C7 + vc[:, None]*(A7 - C7); Fp = A7 + wc[:, None]*(B7 - A7)
chkv("T07 D on line AP", 1e-6 - np.abs(((Dp - A7)[:, 0]*(P7 - A7)[:, 1] - (Dp - A7)[:, 1]*(P7 - A7)[:, 0]))/(1 + nrm(Dp - A7)*nrm(P7 - A7)))
chkv("T07 cevian triangle <= Delta/4", 0.25 - area(Dp, Ep, Fp)/Dl[okw])
close("T07 equality at centroid", 2*0.5**3, 0.25)
# ---- T08 e3-35 equality iff concurrent
X, Y = u*v*w, (1 - u)*(1 - v)*(1 - w)
ident("T08 difference is (X-Y)^2", (X + Y)**2 - 4*(w*(1 - v))*(u*(1 - w))*(v*(1 - u)) - (X - Y)**2)
# ---- T09 bisectors
Pb = (a[:, None]*A + b[:, None]*B + c[:, None]*C)/(a + b + c)[:, None]
ub, vb, wb = c/(b + c), a/(c + a), b/(a + b)
Dp = B + ub[:, None]*(C - B); Ep = C + vb[:, None]*(A - C); Fp = A + wb[:, None]*(B - A)
chkv("T09 area = 2abc/prod(a+b)", 1e-5 - np.abs(area(Dp, Ep, Fp)/Dl - 2*a*b*c/((a + b)*(b + c)*(c + a))))
chkv("T09 <= 1/4", 0.25 - 2*a*b*c/((a + b)*(b + c)*(c + a)))
# ---- T10 u+v+w=1
U3 = norm_sum(pos3(), 1.0); f10 = 1 - U3.sum(1) + (U3[:, 0]*U3[:, 1] + U3[:, 1]*U3[:, 2] + U3[:, 2]*U3[:, 0])
chkv("T10 [DEF]/Delta <= 1/3", 1/3 - f10); close("T10 equality", 1 - 1 + 3/9, 1/3)
# ---- T11, T12 middle intervals
fexp = 1 - (u + v + w) + (u*v + v*w + w*u)
pp, qq, rr, alp = sp.symbols('p q r alpha')
sub = {u: (1 + pp)/3, v: (1 + qq)/3, w: (1 + rr)/3}
ident("T11 f-2/9", fexp.subs(sub) - sp.Rational(2, 9) - ((1 - pp)*(1 - qq)*(1 - rr) + pp*qq*rr)/9)
ident("T11 1/3-f", sp.Rational(1, 3) - fexp.subs(sub) - (pp*(1 - qq) + qq*(1 - rr) + rr*(1 - pp))/9)
sub = {u: alp + (1 - 2*alp)*pp, v: alp + (1 - 2*alp)*qq, w: alp + (1 - 2*alp)*rr}
ident("T12 f - alpha(1-alpha)", fexp.subs(sub) - alp*(1 - alp) - (1 - 2*alp)**2*((1 - pp)*(1 - qq)*(1 - rr) + pp*qq*rr))
ident("T12 upper", 1 - 3*alp + 3*alp**2 - fexp.subs(sub) - (1 - 2*alp)**2*(pp*(1 - qq) + qq*(1 - rr) + rr*(1 - pp)))
ident("T12 gap", (1 - 3*alp + 3*alp**2) - alp*(1 - alp) - (1 - 2*alp)**2)
Z = rng.uniform(1/3, 2/3, (M, 3)); fz = 1 - Z.sum(1) + Z[:, 0]*Z[:, 1] + Z[:, 1]*Z[:, 2] + Z[:, 2]*Z[:, 0]
chkv("T11 numeric lower 2/9", fz - 2/9); chkv("T11 numeric upper 1/3", 1/3 - fz)
close("T11 edge (u,1/3,2/3) constant 2/9", max(abs(1 - (t + 1) + (t/3 + 2/9 + 2*t/3) - 2/9) for t in np.linspace(1/3, 2/3, 11)), 0)
# ---- T13 max of sum of squared sides over closed sides
uu, vv, ww = rng.uniform(0, 1, (3, len(a)))
Dp = B + uu[:, None]*(C - B); Ep = C + vv[:, None]*(A - C); Fp = A + ww[:, None]*(B - A)
S13 = nrm(Dp - Ep)**2 + nrm(Ep - Fp)**2 + nrm(Fp - Dp)**2
bound = np.maximum.reduce([a*a + b*b + c*c, 2*a*a, 2*b*b, 2*c*c])
chkv("T13 sum <= max(...)", bound - S13)
cv = {}
for Dv, Dn in ((B, 'B'), (C, 'C')):
    for Ev, En in ((C, 'C'), (A, 'A')):
        for Fv, Fn in ((A, 'A'), (B, 'B')):
            cv[Dn + En + Fn] = nrm(Dv - Ev)**2 + nrm(Ev - Fv)**2 + nrm(Fv - Dv)**2
true("T13 corner values", np.allclose(cv['BCA'], W) and np.allclose(cv['CAB'], W) and np.allclose(cv['BCB'], 2*a*a) and np.allclose(cv['CCB'], 2*a*a)
     and np.allclose(cv['CCA'], 2*b*b) and np.allclose(cv['CAA'], 2*b*b) and np.allclose(cv['BAA'], 2*c*c) and np.allclose(cv['BAB'], 2*c*c))
uS = sp.symbols('uS'); 
Bx, By, Cx, Cy, Ex, Ey, Fx, Fy = sp.symbols('Bx By Cx Cy Ex Ey Fx Fy')
Dx, Dy = Bx + uS*(Cx - Bx), By + uS*(Cy - By)
expr = (Dx - Ex)**2 + (Dy - Ey)**2 + (Dx - Fx)**2 + (Dy - Fy)**2
ident("T13 leading coefficient 2a^2", sp.Poly(sp.expand(expr), uS).coeffs()[0] - 2*((Cx - Bx)**2 + (Cy - By)**2))
# ---- T14 equilateral side 1: inscribed perimeter >= 3/2
Ae, Be, Ce = np.array([0, 0.]), np.array([1, 0.]), np.array([0.5, math.sqrt(3)/2])
uu, vv, ww = rng.uniform(0, 1, (3, M))
Dp = Be + uu[:, None]*(Ce - Be); Ep = Ce + vv[:, None]*(Ae - Ce); Fp = Ae + ww[:, None]*(Be - Ae)
chkv("T14 perimeter >= 3/2", nrm(Dp - Ep) + nrm(Ep - Fp) + nrm(Fp - Dp) - 1.5)
close("T14 2Delta/R", 2*(math.sqrt(3)/4)/(1/math.sqrt(3)), 1.5)
# ---- T15 pedal perimeter <= 2 max altitude, P in closed triangle
Pi2, _ = interior(A, B, C)
D_, E_, F_ = pedal(Pi2); pp_ = nrm(E_ - F_) + nrm(F_ - D_) + nrm(D_ - E_)
hmax = np.maximum.reduce([2*Dl/a, 2*Dl/b, 2*Dl/c])
chkv("T15 pedal perimeter <= 2 h_max", 2*hmax - pp_)
chkv("T15 pedal perimeter = sum a PA/(2R)", 1e-7 - np.abs(pp_ - (a*nrm(Pi2 - A) + b*nrm(Pi2 - B) + c*nrm(Pi2 - C))/(2*R))/(1 + pp_))
D_, E_, F_ = pedal(A + 0*A); close("T15 value at vertex A = 2h_a", np.abs((nrm(E_ - F_) + nrm(F_ - D_) + nrm(D_ - E_)) - 4*Dl/a).max(), 0, tol=1e-6)
# ---- T16 extouch triangle area r/(2R)
xx, yy, zz = s - a, s - b, s - c
Dp = B + (zz/a)[:, None]*(C - B); Ep = C + (xx/b)[:, None]*(A - C); Fp = A + (yy/c)[:, None]*(B - A)
chkv("T16 extouch area = r/(2R) Delta", 1e-7 - np.abs(area(Dp, Ep, Fp)/Dl - r/(2*R)))
chkv("T16 <= 1/4", 0.25 - r/(2*R))
# A-excircle touches BC at distance s-c from B: check tangency numerically
Ia = (-a[:, None]*A + b[:, None]*B + c[:, None]*C)/(-a + b + c)[:, None]
chkv("T16 A-excircle touch point is foot from I_a", 1e-5 - nrm(foot(Ia, B, C) - (B + (zz/a)[:, None]*(C - B)))/(a))
# ---- T17 equal ratios
tt = rng.uniform(0, 1, len(a))
Dp = B + tt[:, None]*(C - B); Ep = C + tt[:, None]*(A - C); Fp = A + tt[:, None]*(B - A)
S17 = nrm(Dp - Ep)**2 + nrm(Ep - Fp)**2 + nrm(Fp - Dp)**2
chkv("T17 identity", 1e-7 - np.abs(S17 - (1 - 3*tt + 3*tt*tt)*W)/W); chkv("T17 >= W/4", S17 - W/4)
tS = sp.symbols('t'); ident("T17 square", 1 - 3*tS + 3*tS**2 - sp.Rational(1, 4) - 3*(tS - sp.Rational(1, 2))**2)
# ---- T18 obtuse: perimeter > 2 h_a; infimum approached; 2Delta/R below it
ob = np.arccos(np.clip((b*b + c*c - a*a)/(2*b*c), -1, 1)) > math.pi/2 + 1e-6
Ao, Bo, Co, ao, Do_ = A[ob], B[ob], C[ob], a[ob], Dl[ob]
true("T18 enough obtuse samples", ob.sum() > 1000, f"{ob.sum()}")
uu, vv, ww = rng.uniform(1e-6, 1 - 1e-6, (3, ob.sum()))
Dp = Bo + uu[:, None]*(Co - Bo); Ep = Co + vv[:, None]*(Ao - Co); Fp = Ao + ww[:, None]*(Bo - Ao)
chkv("T18 perimeter > 2h_a", nrm(Dp - Ep) + nrm(Ep - Fp) + nrm(Fp - Dp) - 2*(2*Do_/ao))
Dh = foot(Ao, Bo, Co); eps = (1e-7*(2*Do_/ao)/np.maximum(b[ob], c[ob]))[:, None]
Ep = Co + (1 - eps)*(Ao - Co); Fp = Ao + eps*(Bo - Ao)
close("T18 infimum approached", np.abs((nrm(Dh - Ep) + nrm(Ep - Fp) + nrm(Fp - Dh))/(2*(2*Do_/ao)) - 1).max(), 0, tol=1e-5)
Ro = R[ob]; chkv("T18 tempting 2Delta/R < 2h_a", 2*(2*Do_/ao) - 2*Do_/Ro)
# feet of altitudes from B, C outside the sides when A obtuse
fb = foot(Bo, Co, Ao); tpar = ((fb - Co)*(Ao - Co)).sum(1)/((Ao - Co)**2).sum(1)
true("T18 foot from B beyond A", (tpar > 1).all())

# ================= Olympiad problems (c3inscribed-o*) =================
T = tri_sample(M); a, b, c, A, B, C, s, Dl, r, R = coords(T)
An = np.arccos(np.clip((b*b + c*c - a*a)/(2*b*c), -1, 1)); Bn = np.arccos(np.clip((c*c + a*a - b*b)/(2*c*a), -1, 1)); Cn = math.pi - An - Bn
acute = (An < math.pi/2) & (Bn < math.pi/2) & (Cn < math.pi/2)
nd = r/R > 1e-3
def lineint(P1, d1, P2, d2):
    # intersection of P1 + t d1 and P2 + u d2
    det = d1[:, 0]*(-d2[:, 1]) - d1[:, 1]*(-d2[:, 0]); w = P2 - P1
    tt = (w[:, 0]*(-d2[:, 1]) - w[:, 1]*(-d2[:, 0]))/det
    return P1 + tt[:, None]*d1
def rot90(V): return np.column_stack([-V[:, 1], V[:, 0]])
# O1 Belarus 2019: F = meet of tangents at B, C; M, L, N feet from A on FB, FC, BC
def circumcentre(P, Q, S):
    ax, ay = P[:, 0], P[:, 1]; bx, by = Q[:, 0], Q[:, 1]; cx, cy = S[:, 0], S[:, 1]
    dd = 2*(ax*(by - cy) + bx*(cy - ay) + cx*(ay - by))
    ux = ((ax**2 + ay**2)*(by - cy) + (bx**2 + by**2)*(cy - ay) + (cx**2 + cy**2)*(ay - by))/dd
    uy = ((ax**2 + ay**2)*(cx - bx) + (bx**2 + by**2)*(ax - cx) + (cx**2 + cy**2)*(bx - ax))/dd
    return np.column_stack([ux, uy])
O = circumcentre(A, B, C)
ga = acute & nd
Ft = lineint(B, rot90(B - O), C, rot90(C - O))
AM_, AL_, AN_ = dline(A, Ft, B), dline(A, Ft, C), dline(A, B, C)
chkv("O1 Belarus2019 AM = c sin C", (1e-6 - np.abs(AM_ - c*np.sin(Cn))/c)[ga])
chkv("O1 Belarus2019 AM*AL = AN^2", (1e-6 - np.abs(AM_*AL_ - AN_**2)/AN_**2)[ga])
chkv("O1 Belarus2019 AM+AL >= 2AN", ((AM_ + AL_ - 2*AN_)/AN_)[ga])
# O2 Balkan 1999: pedal triangle of G, acute: 4/27 < 2/9 < ratio <= 1/4
G = (A + B + C)/3
Mp, Np, Pp = foot(G, A, B), foot(G, B, C), foot(G, C, A)
rat = area(Mp, Np, Pp)/Dl
chkv("O2 ratio = sum a^2/(36R^2)", (1e-6 - np.abs(rat - (a*a + b*b + c*c)/(36*R*R)))[nd])
chkv("O2 ratio <= 1/4", 0.25 - rat)
chkv("O2 acute: ratio > 2/9", (rat - 2/9)[acute])
true("O2 2/9 > 4/27", 2/9 > 4/27)
chkv("O2 acute: sum sin^2 = 2 + 2 prod cos", 1e-9 - np.abs(np.sin(An)**2 + np.sin(Bn)**2 + np.sin(Cn)**2 - 2 - 2*np.cos(An)*np.cos(Bn)*np.cos(Cn)))
# O3 Korea 2003: P on AB, Q on BC, R on CA (contact points)
x, y, z = s - a, s - b, s - c
Pk = A + (x/c)[:, None]*(B - A); Qk = B + (y/a)[:, None]*(C - B); Rk = C + (z/b)[:, None]*(A - C)
PQ, QR, RP = nrm(Pk - Qk), nrm(Qk - Rk), nrm(Rk - Pk)
chkv("O3 PQ = 2y sin(B/2)", (1e-6 - np.abs(PQ - 2*y*np.sin(Bn/2))/PQ)[nd])
S3 = a/PQ + b/QR + c/RP
chkv("O3 Korea2003 sum >= 6", (S3 - 6)[nd])
chkv("O3 sin(B/2) <= b/(a+c)", b/(a + c) - np.sin(Bn/2))
X = pos3(200000); xx, yy, zz = X.T
low = (yy+zz)*(2*yy+xx+zz)/(2*yy*(zz+xx)) + (zz+xx)*(2*zz+yy+xx)/(2*zz*(xx+yy)) + (xx+yy)*(2*xx+yy+zz)/(2*xx*(yy+zz))
chkv("O3 Ravi lower bound >= 6", (low - 6)/low)
X1, Y1, Z1 = sp.symbols('X1 Y1 Z1', positive=True)
ident("O3 split", (Y1+Z1)*(2*Y1+X1+Z1)/(2*Y1*(Z1+X1)) - ((Y1+Z1)/(2*Y1) + (Y1+Z1)/(X1+Z1)))
# O4 ISL 1996 G4: equilateral, P inside
E3 = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3)/2]])
n4 = 100000; w4 = rng.dirichlet([1, 1, 1], n4); w4[:n4//10] = rng.dirichlet([0.05]*3, n4//10)
Ae, Be, Ce = np.tile(E3[0], (n4, 1)), np.tile(E3[1], (n4, 1)), np.tile(E3[2], (n4, 1))
Pe = w4[:, :1]*Ae + w4[:, 1:2]*Be + w4[:, 2:3]*Ce
A1 = lineint(Ae, Pe - Ae, Be, Ce - Be); B1 = lineint(Be, Pe - Be, Ce, Ae - Ce); C1 = lineint(Ce, Pe - Ce, Ae, Be - Ae)
lhs4 = nrm(A1 - B1)*nrm(B1 - C1)*nrm(C1 - A1); rhs4 = nrm(A1 - Be)*nrm(B1 - Ce)*nrm(C1 - Ae)
chkv("O4 ISL1996G4 product inequality", (lhs4 - rhs4)/lhs4)
chkv("O4 Ceva", 1e-7 - np.abs(nrm(A1 - Be)*nrm(B1 - Ce)*nrm(C1 - Ae) - nrm(A1 - Ce)*nrm(B1 - Ae)*nrm(C1 - Be)))
cen = np.array([[0.5, math.sqrt(3)/6]]); A1c = lineint(E3[[0]], cen - E3[[0]], E3[[1]], E3[[2]] - E3[[1]])
close("O4 equality at centre (midpoint)", A1c[0, 0], 0.75)
# O5 China TST 2002: a >= b >= c, P inside AEF, PR + PQ + RQ < b
srt = np.sort(T, 1)[:, ::-1]  # a >= b >= c
a5, b5, c5, A5, B5, C5, s5, D5, r5, R5 = coords(srt)
An5 = np.arccos(np.clip((b5*b5 + c5*c5 - a5*a5)/(2*b5*c5), -1, 1))
E5 = A5 + (c5/(a5 + c5))[:, None]*(C5 - A5); F5 = A5 + (b5/(a5 + b5))[:, None]*(B5 - A5)
P5, _ = interior(A5, E5, F5)
f5 = dline(P5, A5, B5) + dline(P5, A5, C5) + nrm(foot(P5, A5, B5) - foot(P5, A5, C5))
chkv("O5 ChinaTST2002 sum < b", (b5 - f5)/b5)
chkv("O5 RQ = AP sin A", 1e-6 - np.abs(nrm(foot(P5, A5, B5) - foot(P5, A5, C5)) - nrm(P5 - A5)*np.sin(An5))/b5)
chkv("O5 vertex E: 2 AE sinA < b", (b5 - 2*nrm(E5 - A5)*np.sin(An5))/b5)
chkv("O5 vertex F: 2 AF sinA < b", (b5 - 2*nrm(F5 - A5)*np.sin(An5))/b5)
# O6 ISL 1999 G1: k + PA + PB + PC < perimeter, P in the closed triangle
P6, _ = interior(A, B, C)
d6 = np.column_stack([nrm(P6 - A), nrm(P6 - B), nrm(P6 - C)])
g6 = d6.min(1) + d6.sum(1)
chkv("O6 ISL1999G1 interior", (2*s - g6)/(2*s))
# boundary sweep: points on BC
tb = rng.uniform(0, 1, len(a)); Pb = B + tb[:, None]*(C - B)
db = np.column_stack([nrm(Pb - A), nrm(Pb - B), nrm(Pb - C)])
chkv("O6 boundary", (2*s - db.min(1) - db.sum(1))/(2*s))
Mm = (B + C)/2
chkv("O6 m_a + a/2 < b + c", (b + c - nrm(Mm - A) - a/2)/(b + c))
chkv("O6 acute: 2s > 4R", (2*s - 4*R)[acute])
finish()
