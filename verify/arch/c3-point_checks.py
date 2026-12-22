import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section "Let P be a Point ..." (c3-point). Points are rows (x, y); interior points by barycentric sampling.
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
def foot(P, U, W):
    d = W - U; t = ((P - U)*d).sum(1)/(d*d).sum(1); return U + t[:, None]*d
def dline(P, U, W): return nrm(P - foot(P, U, W))
T = triangles(M); Q = pos3(M//4); Q[:, 0] *= 1e-4
T = np.vstack([T, np.column_stack([Q[:, 1] + Q[:, 2], Q[:, 2] + Q[:, 0], Q[:, 0] + Q[:, 1]]), [[1, 1, 1], [3, 4, 5], [2, 2, 3]]])
a, b, c, A, B, C, s, Dl, r, R = coords(T)
wt = rng.dirichlet([1, 1, 1], len(a)); k = len(a)//10; wt[:k] = rng.dirichlet([0.1, 0.1, 0.1], k); wt = np.clip(wt, 1e-12, None); wt /= wt.sum(1, keepdims=True)
P = wt[:, :1]*A + wt[:, 1:2]*B + wt[:, 2:3]*C
Ra, Rb, Rc = nrm(P - A), nrm(P - B), nrm(P - C); pa, pb, pc = dline(P, B, C), dline(P, C, A), dline(P, A, B)
ha, hb, hc = 2*Dl/a, 2*Dl/b, 2*Dl/c
Aa = np.arccos(np.clip((b*b + c*c - a*a)/(2*b*c), -1, 1)); Bb = np.arccos(np.clip((c*c + a*a - b*b)/(2*c*a), -1, 1)); Cc = math.pi - Aa - Bb
chkv("area identity sum a p_a = 2 Delta", 1e-5 - np.abs(a*pa + b*pb + c*pc - 2*Dl)/(2*Dl))
# ---- T01
W = a*a + b*b + c*c
chkv("T01 sum p^2 >= 4D^2/W", pa**2 + pb**2 + pc**2 - 4*Dl**2/W)
Kp = (a[:, None]**2*A + b[:, None]**2*B + c[:, None]**2*C)/W[:, None]
chkv("T01 equality at K: p_a = 2 D a / W", 1e-5 - np.abs(dline(Kp, B, C) - 2*Dl*a/W)/(2*Dl*a/W))
# ---- T02
chkv("T02 sum p >= h_min", pa + pb + pc - np.minimum.reduce([ha, hb, hc]))
close("T02 Viviani equilateral", (pa + pb + pc)[-3], ha[-3])
# ---- T03
chkv("T03 sum sqrt p <= sqrt(sum h)", np.sqrt(ha + hb + hc) - np.sqrt(pa) - np.sqrt(pb) - np.sqrt(pc))
Q3 = ((1/a)[:, None]*A + (1/b)[:, None]*B + (1/c)[:, None]*C)/(1/a + 1/b + 1/c)[:, None]
q3 = np.sqrt(dline(Q3, B, C)) + np.sqrt(dline(Q3, C, A)) + np.sqrt(dline(Q3, A, B))
close("T03 equality at (1/a:1/b:1/c)", np.abs(q3/np.sqrt(ha + hb + hc) - 1).max(), 0, tol=1e-5)
chkv("T03 that point has p proportional to 1/a^2", 1e-5 - np.abs(dline(Q3, B, C)*a*a/(dline(Q3, C, A)*b*b) - 1))
# ---- T04
mid = 2*(a/np.sqrt(b*c) + b/np.sqrt(c*a) + c/np.sqrt(a*b))
chkv("T04 sum R/p >= 2 sum a/sqrt(bc)", Ra/pa + Rb/pb + Rc/pc - mid); chkv("T04 middle >= 6", mid - 6)
chkv("T04 reflected lemma a Ra >= c pb + b pc", a*Ra - (c*pb + b*pc))
Ae, Be, Ce = np.array([[0, 0.]]), np.array([[2, 0.]]), np.array([[1, math.sqrt(3)]]); Oe = (Ae + Be + Ce)/3
close("T04 equilateral centre value 6", 3*nrm(Oe - Ae)[0]/dline(Oe, Be, Ce)[0], 6)
# ---- T05
chkv("T05 a PA >= b pb + c pc", a*Ra - (b*pb + c*pc))
chkv("T05 sum a PA >= 4 Delta", a*Ra + b*Rb + c*Rc - 4*Dl)
ac = (Aa < math.pi/2) & (Bb < math.pi/2) & (Cc < math.pi/2)
def circumcentre(P1, P2, P3):
    ax, ay = P1.T; bx, by = P2.T; cx, cy = P3.T
    d = 2*(ax*(by - cy) + bx*(cy - ay) + cx*(ay - by))
    ux = ((ax*ax + ay*ay)*(by - cy) + (bx*bx + by*by)*(cy - ay) + (cx*cx + cy*cy)*(ay - by))/d
    uy = ((ax*ax + ay*ay)*(cx - bx) + (bx*bx + by*by)*(ax - cx) + (cx*cx + cy*cy)*(bx - ax))/d
    return np.column_stack([ux, uy])
O = circumcentre(A, B, C); H = A + B + C - 2*O
Ac, Bc, Cc_, Hc, ac_ = A[ac], B[ac], C[ac], H[ac], a[ac]
v5 = ac_*nrm(Hc - Ac) + b[ac]*nrm(Hc - Bc) + c[ac]*nrm(Hc - Cc_) - 4*Dl[ac]
close("T05 equality at H (acute)", np.abs(v5/Dl[ac]).max(), 0, tol=1e-6)
# ---- T06
Oa, Ra_ = O[ac], R[ac]; ra_ = r[ac]
close("T06 sum of distances from O = R + r", np.abs((dline(Oa, Bc, Cc_) + dline(Oa, Cc_, Ac) + dline(Oa, Ac, Bc))/(Ra_ + ra_) - 1).max(), 0, tol=1e-6)
chkv("T06 EM at O <=> Euler", 3*Ra_ - 2*(Ra_ + ra_))
cA, cB, cC = np.cos(Aa[ac]), np.cos(Bb[ac]), np.cos(Cc[ac])
close("T06 H to BC = 2R cosB cosC", np.abs(dline(Hc, Bc, Cc_) - 2*Ra_*cB*cC).max()/Ra_.max(), 0, tol=1e-6)
close("T06 AH = 2R cos A", np.abs(nrm(Hc - Ac) - 2*Ra_*cA).max()/Ra_.max(), 0, tol=1e-6)
s_ = s[ac]; chkv("T06 EM at H gives s^2 <= 6R^2+2Rr-r^2", 6*Ra_**2 + 2*Ra_*ra_ - ra_**2 - s_**2)
Rs, rs = sp.symbols('R r', positive=True)
ident("T06 weaker than Gerretsen", 6*Rs**2 + 2*Rs*rs - rs**2 - (4*Rs**2 + 4*Rs*rs + 3*rs**2) - 2*(Rs - 2*rs)*(Rs + rs))
# ---- T07 weighted Fermat: PA + sqrt2 PB + PC >= sqrt(a^2+c^2+4Delta), every P in the plane
Pz = (A + B + C)/3 + rng.standard_normal((len(a), 2))*(a + b + c)[:, None]
for nm, PP in (("plane", Pz), ("interior", P)):
    chkv(f"T07 bound ({nm})", nrm(PP - A) + math.sqrt(2)*nrm(PP - B) + nrm(PP - C) - np.sqrt(a*a + c*c + 4*Dl))
th, xs, ys = sp.symbols('theta x y', real=True)
ident("T07 cosine rule: -cos(B+90)=sin B", -sp.cos(th + sp.pi/2) - sp.sin(th)); ident("T07 cos(270-B) = -sin B", sp.cos(3*sp.pi/2 - th) + sp.sin(th))
# minimisation on sample triangles: equality iff B<90, A,C<135
def fmin(Av, Bv, Cv):
    f = lambda X: nrm(X - Av) + math.sqrt(2)*nrm(X - Bv) + nrm(X - Cv)
    lo = np.minimum.reduce([Av, Bv, Cv]) - 0.5; hi = np.maximum.reduce([Av, Bv, Cv]) + 0.5
    g = np.stack(np.meshgrid(np.linspace(lo[0], hi[0], 300), np.linspace(lo[1], hi[1], 300)), -1).reshape(-1, 2)
    x = g[f(g).argmin()]; st = (hi - lo).max()/300
    for _ in range(60):
        cand = x + st*np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [.7, .7], [-.7, .7], [.7, -.7], [-.7, -.7]])
        v = f(cand); j = v.argmin()
        if v[j] < f(x[None])[0]: x = cand[j]
        else: st /= 2
    return f(x[None])[0], x
ok_in, ok_out = True, True; cnt_in = cnt_out = 0
for i in range(60):
    tt = triangles(1)[0]*1.0; tt = tt/tt.max()
    aa, bb, cc = tt; A1 = np.zeros(2); B1 = np.array([cc, 0.]); cosA = (bb*bb + cc*cc - aa*aa)/(2*bb*cc); C1 = np.array([bb*cosA, bb*math.sqrt(max(0, 1 - cosA**2))])
    ss = (aa + bb + cc)/2; DD = math.sqrt(max(ss*(ss - aa)*(ss - bb)*(ss - cc), 0))
    if DD < 1e-3: continue
    angA = math.degrees(math.acos(cosA)); angB = math.degrees(math.acos((cc*cc + aa*aa - bb*bb)/(2*cc*aa))); angC = 180 - angA - angB
    m, x = fmin(A1, B1, C1); bnd = math.sqrt(aa*aa + cc*cc + 4*DD)
    if angB < 89 and angA < 134 and angC < 134:
        cnt_in += 1; ok_in &= abs(m - bnd) < 1e-5*bnd
        u1, u2 = A1 - x, B1 - x; ang = math.degrees(math.acos(np.dot(u1, u2)/np.linalg.norm(u1)/np.linalg.norm(u2)))
        ok_in &= abs(ang - 135) < 0.05
    elif angB > 91 or angA > 136 or angC > 136:
        cnt_out += 1; ok_out &= m > bnd + 1e-7
true("T07 min = bound and angle 135 when B<90, A,C<135", ok_in and cnt_in > 5, f"{cnt_in} triangles")
true("T07 min > bound otherwise", ok_out and cnt_out > 3, f"{cnt_out} triangles")
chkv("T07 weight>=2: value >= c+a", nrm(Pz - A) + 2*nrm(Pz - B) + nrm(Pz - C) - (c + a))
# ---- T08 and T19
X3 = pos3()
x, y, z = X3.T
q = lambda u, v: np.sqrt(u*u + u*v + v*v)
chkv("T08 triangle inequality form", q(x, y) + q(y, z) - q(z, x))
true("T08 strict", (q(x, y) + q(y, z) - q(z, x) > 0).all())
chkv("T19 sum >= sqrt3 (x+y+z)", q(x, y) + q(y, z) + q(z, x) - math.sqrt(3)*(x + y + z))
ident("T19 termwise", xs**2 + xs*ys + ys**2 - sp.Rational(3, 4)*(xs + ys)**2 - (xs - ys)**2/4)
# 120-degree configuration: XY^2 = x^2+xy+y^2
ang = np.array([0, 2*math.pi/3, 4*math.pi/3]); Xp = x[:, None]*np.array([1, 0]); Yp = y[:, None]*np.array([math.cos(ang[1]), math.sin(ang[1])])
chkv("T08 cosine rule 120", 1e-9 - np.abs(nrm(Xp - Yp) - q(x, y))/q(x, y))
# ---- T09 equilateral: PA^2 < PB^2+PC^2+PB PC
Ae, Be, Ce = np.array([0, 0.]), np.array([1, 0.]), np.array([0.5, math.sqrt(3)/2])
we = rng.dirichlet([1, 1, 1], M); we[:M//10] = rng.dirichlet([.1, .1, .1], M//10); we = np.clip(we, 1e-12, None); we /= we.sum(1, keepdims=True)
Pe = we[:, :1]*Ae + we[:, 1:2]*Be + we[:, 2:3]*Ce
PA_, PB_, PC_ = nrm(Pe - Ae), nrm(Pe - Be), nrm(Pe - Ce)
true("T09 strict inequality", (PB_**2 + PC_**2 + PB_*PC_ - PA_**2 > 0).all())
angBPC = np.arccos(np.clip(((Be - Pe)*(Ce - Pe)).sum(1)/(PB_*PC_), -1, 1))
chkv("T09 identity PA^2 = PB^2+PC^2-2PB PC cos(BPC-60)", 1e-7 - np.abs(PA_**2 - (PB_**2 + PC_**2 - 2*PB_*PC_*np.cos(angBPC - math.pi/3))))
# T09: P inside angle AP'C after the rotation about C taking B to A
def _rot(V, Cc, t): 
    d = V - Cc; return Cc + np.column_stack([d[:, 0]*math.cos(t) - d[:, 1]*math.sin(t), d[:, 0]*math.sin(t) + d[:, 1]*math.cos(t)])
_dB, _dA = Be - Ce, Ae - Ce
_t = math.atan2(_dA[1], _dA[0]) - math.atan2(_dB[1], _dB[0])
true("T09 rotation takes B to A", np.abs(_rot(Be[None], Ce, _t) - Ae).max() < 1e-12)
Pp = _rot(Pe, Ce, _t)
def _ang(U, V, W):
    u, w = U - V, W - V; return np.abs(np.arctan2(u[:, 0]*w[:, 1] - u[:, 1]*w[:, 0], (u*w).sum(1)))
_angBPC = _ang(np.broadcast_to(Be, Pe.shape), Pe, np.broadcast_to(Ce, Pe.shape))
AeM, CeM = np.broadcast_to(Ae, Pe.shape), np.broadcast_to(Ce, Pe.shape)
chkv("T09 ray P'P inside angle AP'C", 1e-9 - np.abs(_ang(AeM, Pp, Pe) + _ang(Pe, Pp, CeM) - _ang(AeM, Pp, CeM)))
_far = np.minimum(PB_, PC_) > 1e-6   # away from B and C the angles are well conditioned in floating point
true("T09 enough samples away from B, C", _far.sum() > 0.9*len(PC_))
chkv("T09 angle PP'A = BPC - 60", 1e-9 - np.abs(_ang(Pe, Pp, AeM) - (_angBPC - math.pi/3))[_far])
chkv("T09 BPC > 60 inside", angBPC - math.pi/3)
# T07: in the equilateral triangle the equality point exists
_A, _B, _C = np.array([0., 0.]), np.array([0.5, math.sqrt(3)/2]), np.array([1., 0.])
_M = (_A + _C)/2; _P = _M + np.array([0, 0.5])
def _a1(U, V, W):
    u, w = U - V, W - V; return math.degrees(math.acos(np.dot(u, w)/np.linalg.norm(u)/np.linalg.norm(w)))
close("T07 equilateral: angle CPA = 90", _a1(_C, _P, _A), 90, tol=1e-9)
close("T07 equilateral: angle APB = 135", _a1(_A, _P, _B), 135, tol=1e-9)
close("T07 equilateral: angle BPC = 135", _a1(_B, _P, _C), 135, tol=1e-9)
true("T07 equilateral: P inside (height > AC/2)", math.sqrt(3)/2 > 0.5)
close("T07 equilateral: value = bound", np.linalg.norm(_P-_A) + math.sqrt(2)*np.linalg.norm(_P-_B) + np.linalg.norm(_P-_C), math.sqrt(1 + 1 + math.sqrt(3)), tol=1e-9)
okw = (we > 1e-6).all(1); true("T09 60 < angle BPC < 180", ((angBPC > math.pi/3) & (angBPC < math.pi))[okw].all())
Pb = (Be + 0.3*(Ce - Be) + 1e-9*(Ae - Be))[None]; v = (nrm(Pb - Be)**2 + nrm(Pb - Ce)**2 + nrm(Pb - Be)*nrm(Pb - Ce) - nrm(Pb - Ae)**2)[0]
close("T09 approached on side BC", v, 0, tol=1e-6)
chkv("T09 PA^2 > (PB-PC)^2", PA_**2 - (PB_ - PC_)**2)
# ---- T10..T13 cevians
al, be, ga = wt.T
Dp = B + (ga/(be + ga))[:, None]*(C - B); Ep = C + (al/(ga + al))[:, None]*(A - C); Fp = A + (be/(al + be))[:, None]*(B - A)
chkv("T10 PD/AD = alpha", 1e-6 - np.abs(nrm(P - Dp)/nrm(A - Dp) - al))
X_, Y_, Z_ = nrm(A - P)/nrm(P - Dp), nrm(B - P)/nrm(P - Ep), nrm(C - P)/nrm(P - Fp)
okc = np.isfinite(X_*Y_*Z_) & (np.minimum.reduce([al, be, ga]) > 1e-6)
chkv("T10 product >= 8", (X_*Y_*Z_ - 8)[okc]); chkv("T10 sum >= 6", (X_ + Y_ + Z_ - 6)[okc])
alS, beS, gaS = sp.symbols('alpha beta gamma', positive=True)
Xs, Ys, Zs = (beS + gaS)/alS, (gaS + alS)/beS, (alS + beS)/gaS
ident("T11 XYZ = X+Y+Z+2 on the simplex", (Xs*Ys*Zs - Xs - Ys - Zs - 2).subs(gaS, 1 - alS - beS))
chkv("T11 XY+YZ+ZX >= 12", (X_*Y_ + Y_*Z_ + Z_*X_ - 12)[okc])
chkv("T11 identity numeric", (1e-6 - np.abs(X_*Y_*Z_ - X_ - Y_ - Z_ - 2)/(X_*Y_*Z_))[okc])
AD, BE, CF = nrm(A - Dp), nrm(B - Ep), nrm(C - Fp)
chkv("T12 PD+PE+PF <= max cevian", np.maximum.reduce([AD, BE, CF]) - (nrm(P - Dp) + nrm(P - Ep) + nrm(P - Fp)))
# T13: triangle at BC with apex P, sides parallel to AB, AC: base points X on BC
def inter(P0, d0, U, Wv):  # intersection of line P0 + t d0 with line U-W
    e = Wv - U; den = d0[:, 0]*e[:, 1] - d0[:, 1]*e[:, 0]
    t = ((U - P0)[:, 0]*e[:, 1] - (U - P0)[:, 1]*e[:, 0])/den; return P0 + t[:, None]*d0
def tarea(P1, P2, P3): return 0.5*np.abs((P2 - P1)[:, 0]*(P3 - P1)[:, 1] - (P2 - P1)[:, 1]*(P3 - P1)[:, 0])
Xa = inter(P, B - A, B, C); Ya = inter(P, C - A, B, C)
chkv("T13 small triangle area = alpha^2 Delta", 1e-6 - np.abs(tarea(P, Xa, Ya)/Dl - al**2))
chkv("T13 sum alpha^2 >= 1/3", al**2 + be**2 + ga**2 - 1/3)
# ---- T14 Fermat value < 2s - max (angles < 120)
small = (Aa < 2*math.pi/3) & (Bb < 2*math.pi/3) & (Cc < 2*math.pi/3)
Fv = np.sqrt(W/2 + 2*math.sqrt(3)*Dl)
chkv("T14 Fermat value < a+b+c-max", ((a + b + c - np.maximum.reduce([a, b, c])) - Fv)[small])
true("T14 strict", (((a + b + c - np.maximum.reduce([a, b, c])) - Fv)[small][:-3] > 0).all())
# ---- T15 A >= 120: min = b + c at A
big = Aa >= 2*math.pi/3
Pz2 = Pz[big]
chkv("T15 PA+PB+PC >= b+c (A>=120)", (nrm(Pz2 - A[big]) + nrm(Pz2 - B[big]) + nrm(Pz2 - C[big])) - (b + c)[big])
true("T15 enough samples", big.sum() > 1000, f"{big.sum()}")
chkv("T15 Fermat bound below b+c", ((b + c)**2 - (W/2 + 2*math.sqrt(3)*Dl))[big])
As_ = sp.symbols('A_', positive=True)
ident("T15 sqrt3 sinA - cosA = 2 sin(A-30)", sp.sqrt(3)*sp.sin(As_) - sp.cos(As_) - 2*sp.sin(As_ - sp.pi/6))
bS, cS = sp.symbols('b c', positive=True); a2 = bS**2 + cS**2 - 2*bS*cS*sp.cos(As_)
ident("T15 gap formula", (bS + cS)**2 - ((a2 + bS**2 + cS**2)/2 + 2*sp.sqrt(3)*sp.Rational(1, 2)*bS*cS*sp.sin(As_)) - 2*bS*cS*(1 - sp.sin(As_ - sp.pi/6)))
true("T15 |u+v|<=1 iff A>=120", abs(2 + 2*math.cos(2*math.pi/3) - 1) < 1e-12)
# ---- T16 decoy
Bq, Cq, Aq, Pq = np.array([-1, 0.]), np.array([1, 0.]), np.array([0, math.sqrt(3)]), np.array([[0, -1.]])
lhs = nrm(Pq - Aq) + nrm(Pq - Bq) + nrm(Pq - Cq); rhs = 2*(dline(Pq, Bq[None], Cq[None]) + dline(Pq, Cq[None], Aq[None]) + dline(Pq, Aq[None], Bq[None]))
close("T16 lhs = 1+sqrt3+2sqrt2", lhs[0], 1 + math.sqrt(3) + 2*math.sqrt(2)); close("T16 rhs = 4+2sqrt3", rhs[0], 4 + 2*math.sqrt(3))
true("T16 counterexample", lhs[0] < rhs[0], f"{lhs[0]:.4f} < {rhs[0]:.4f}")
Pf = np.array([[0, -1e6]]); lf = nrm(Pf - Aq) + nrm(Pf - Bq) + nrm(Pf - Cq); rf = 2*(dline(Pf, Bq[None], Cq[None]) + dline(Pf, Cq[None], Aq[None]) + dline(Pf, Aq[None], Bq[None]))
close("T16 far ratio 3/4", (lf/rf)[0], 0.75, tol=1e-5)
chkv("T16 EM inside (sanity)", Ra + Rb + Rc - 2*(pa + pb + pc))
# ---- T17, T18
chkv("T17 PA >= (pb+pc)/(2 sin(A/2))", Ra - (pb + pc)/(2*np.sin(Aa/2)))
chkv("T17 sum >= 3", Ra/(pb + pc) + Rb/(pc + pa) + Rc/(pa + pb) - 3)
chkv("T17 sum 1/sin(A/2) >= 6", 1/np.sin(Aa/2) + 1/np.sin(Bb/2) + 1/np.sin(Cc/2) - 6)
prod_p = (pa + pb)*(pb + pc)*(pc + pa)
chkv("T18 PA PB PC >= R/(2r) prod", (Ra*Rb*Rc - R/(2*r)*prod_p)/(Ra*Rb*Rc))
chkv("T18 R/(2r) prod >= 8 papbpc", (R/(2*r)*prod_p - 8*pa*pb*pc)/prod_p)
nd = r/R > 1e-3; chkv("T18 prod sin(A/2) = r/(4R)", (1e-6 - np.abs(np.sin(Aa/2)*np.sin(Bb/2)*np.sin(Cc/2)*4*R/r - 1))[nd])

# ================= Olympiad problems (c3point-o*) =================
np.seterr(all='ignore')  # degenerate auxiliary triangles are masked out below
T = triangles(M); Q = pos3(M//4); Q[:, 0] *= 1e-4
T = np.vstack([T, np.column_stack([Q[:, 1] + Q[:, 2], Q[:, 2] + Q[:, 0], Q[:, 0] + Q[:, 1]]), [[1, 1, 1], [3, 4, 5], [2, 2, 3]]])
a, b, c, A, B, C, s, Dl, r, R = coords(T)
Aa = np.arccos(np.clip((b*b + c*c - a*a)/(2*b*c), -1, 1)); Bb = np.arccos(np.clip((c*c + a*a - b*b)/(2*c*a), -1, 1)); Cc = math.pi - Aa - Bb
wt = rng.dirichlet([1, 1, 1], len(a)); k = len(a)//10; wt[:k] = rng.dirichlet([0.1, 0.1, 0.1], k); wt = np.clip(wt, 1e-12, None); wt /= wt.sum(1, keepdims=True)
P = wt[:, :1]*A + wt[:, 1:2]*B + wt[:, 2:3]*C
al, be, ga = wt.T
Ra, Rb, Rc = nrm(P - A), nrm(P - B), nrm(P - C); pa, pb, pc = dline(P, B, C), dline(P, C, A), dline(P, A, B)
nd = r/R > 1e-3
def ang(U, V, W):  # angle at V between VU and VW
    x1 = U - V; x2 = W - V
    return np.arccos(np.clip((x1*x2).sum(1)/(nrm(x1)*nrm(x2)), -1, 1))
def lineint(P1, d1, P2, d2):
    det = d1[:, 0]*(-d2[:, 1]) - d1[:, 1]*(-d2[:, 0]); w = P2 - P1
    tt = (w[:, 0]*(-d2[:, 1]) - w[:, 1]*(-d2[:, 0]))/det
    return P1 + tt[:, None]*d1
# O1 Mediterranean 2006: hexagon >= 2/3 area
A1 = lineint(P, B - A, B, C - B); B2 = lineint(P, B - A, C, A - C)       # through P parallel to AB
B1 = lineint(P, C - B, C, A - C); C2 = lineint(P, C - B, A, B - A)       # parallel to BC
C1 = lineint(P, A - C, A, B - A); A2 = lineint(P, A - C, B, C - B)       # parallel to CA
H = [A1, A2, B1, B2, C1, C2]
def poly_area(Ps):
    x = np.stack([q[:, 0] for q in Ps], 1); y = np.stack([q[:, 1] for q in Ps], 1)
    return 0.5*np.abs((x*np.roll(y, -1, 1) - np.roll(x, -1, 1)*y).sum(1))
hx = poly_area(H)
chkv("O1 Med2006 hexagon >= 2/3 area", (hx - 2*Dl/3)/Dl)
chkv("O1 Med2006 stated bound: hexagon > 1/2 area", (hx - Dl/2)/Dl - 1e-9)
chkv("O1 hexagon = (1 - sum alpha beta) Delta", (1e-5 - np.abs(hx/Dl - (1 - (al*be + be*ga + ga*al))))[nd])
G = (A + B + C)/3
close("O1 equality at G", poly_area([lineint(G[-3:-2], (B - A)[-3:-2], B[-3:-2], (C - B)[-3:-2]), lineint(G[-3:-2], (A - C)[-3:-2], B[-3:-2], (C - B)[-3:-2]),
      lineint(G[-3:-2], (C - B)[-3:-2], C[-3:-2], (A - C)[-3:-2]), lineint(G[-3:-2], (B - A)[-3:-2], C[-3:-2], (A - C)[-3:-2]),
      lineint(G[-3:-2], (A - C)[-3:-2], A[-3:-2], (B - A)[-3:-2]), lineint(G[-3:-2], (C - B)[-3:-2], A[-3:-2], (B - A)[-3:-2])])[0]/Dl[-3], 2/3)
# O2 IMO 1991 P5: min of angles PAB, PBC, PCA <= 30 deg
m2 = np.minimum(np.minimum(ang(P, A, B), ang(P, B, C)), ang(P, C, A))
chkv("O2 IMO1991P5 min angle <= 30", (math.pi/6 + 1e-9 - m2))
chkv("O2 Erdos-Mordell used", Ra + Rb + Rc - 2*(pa + pb + pc))
# O4 Austrian-Polish 2003: (GA+GB+GC)^2 >= (a^2+b^2+c^2)/2 + 2 sqrt3 Delta, equality iff equilateral
g4 = (nrm(G - A) + nrm(G - B) + nrm(G - C))**2 - ((a*a + b*b + c*c)/2 + 2*math.sqrt(3)*Dl)
chkv("O4 AusPol2003 centroid sum >= Fermat bound", g4/(a*a + b*b + c*c))
close("O4 equality equilateral", g4[-3], 0)
true("O4 strict for non-equilateral (sampled)", (g4[:-3][np.ptp(T[:-3], 1)/T[:-3].max(1) > 1e-2] > 0).all())
# O5 ISL 1996 G7: acute, OA'.OB'.OC' >= 8R^3; OA' = R^2/OD
def circumcentre(P1, Q1, S1):
    ax, ay = P1[:, 0], P1[:, 1]; bx, by = Q1[:, 0], Q1[:, 1]; cx, cy = S1[:, 0], S1[:, 1]
    dd = 2*(ax*(by - cy) + bx*(cy - ay) + cx*(ay - by))
    ux = ((ax**2 + ay**2)*(by - cy) + (bx**2 + by**2)*(cy - ay) + (cx**2 + cy**2)*(ay - by))/dd
    uy = ((ax**2 + ay**2)*(cx - bx) + (bx**2 + by**2)*(ax - cx) + (cx**2 + cy**2)*(bx - ax))/dd
    return np.column_stack([ux, uy])
acute = (Aa < math.pi/2 - 1e-3) & (Bb < math.pi/2 - 1e-3) & (Cc < math.pi/2 - 1e-3) & nd
O = circumcentre(A, B, C)
def second(Aq, Bq, Cq):
    # second intersection of line AO with circle BOC
    K = circumcentre(Bq, O, Cq); rad = nrm(Bq - K); dvec = O - Aq; dvec = dvec/nrm(dvec)[:, None]
    # O + t d on circle: |O - K + t d|^2 = rad^2 ; t=0 is a root, other t = -2 (O-K).d
    tq = -2*((O - K)*dvec).sum(1); return O + tq[:, None]*dvec
Ap, Bp, Cp = second(A, B, C), second(B, C, A), second(C, A, B)
prod5 = nrm(Ap - O)*nrm(Bp - O)*nrm(Cp - O)
chkv("O5 ISL1996G7 product >= 8R^3", ((prod5 - 8*R**3)/R**3)[acute])
Dd = lineint(A, O - A, B, C - B)
chkv("O5 OA'.OD = R^2", (1e-6 - np.abs(nrm(Ap - O)*nrm(Dd - O) - R*R)/(R*R))[acute])
alO = 0.5*np.abs((B - O)[:, 0]*(C - O)[:, 1] - (B - O)[:, 1]*(C - O)[:, 0])/Dl
chkv("O5 OD/AD = alpha_O", (1e-6 - np.abs(nrm(Dd - O)/nrm(Dd - A) - alO))[acute])
# O6 ISL 2001 G4: p(M) = pa pb pc/(PA PB PC) <= prod sin(A/2) = r/(4R) <= 1/8, max at I
p6 = pa*pb*pc/(Ra*Rb*Rc)
chkv("O6 ISL2001G4 p(M) <= r/(4R)", (r/(4*R) - p6)*R/r)
Iv = (a[:, None]*A + b[:, None]*B + c[:, None]*C)/(2*s)[:, None]
pI = r**3/(nrm(Iv - A)*nrm(Iv - B)*nrm(Iv - C))
chkv("O6 value at I = r/(4R)", (1e-6 - np.abs(pI*4*R/r - 1))[nd])
chkv("O6 EF >= (pb+pc) cos(A/2)", nrm(foot(P, C, A) - foot(P, A, B)) - (pb + pc)*np.cos(Aa/2))
chkv("O6 r/(4R) <= 1/8", 0.125 - r/(4*R))
# O7 ISL 2002 G2: Fermat point F, AB + AC >= 4 DE
ok7 = (Aa < 2*math.pi/3 - 1e-2) & (Bb < 2*math.pi/3 - 1e-2) & (Cc < 2*math.pi/3 - 1e-2) & nd
# Fermat point via apex construction: line from C to apex of equilateral on AB (outside) meets line from A to apex on BC
def apex(U, V, W):  # apex of equilateral triangle on UV, on the side opposite to W
    mid = (U + V)/2; dv = V - U; nrmv = np.column_stack([-dv[:, 1], dv[:, 0]])*math.sqrt(3)/2
    sgn = np.sign(((W - mid)*nrmv).sum(1)); return mid - sgn[:, None]*nrmv
Xc = apex(A, B, C); Xa = apex(B, C, A)
Fp = lineint(C, Xc - C, A, Xa - A)
chkv("O7 Fermat angles 120", (1e-5 - np.abs(ang(A, Fp, B) - 2*math.pi/3))[ok7])
D7 = lineint(B, Fp - B, A, C - A); E7 = lineint(C, Fp - C, A, B - A)
chkv("O7 ISL2002G2 AB + AC >= 4DE", ((b + c - 4*nrm(D7 - E7))/(b + c))[ok7])
xF, yF, zF = nrm(Fp - A), nrm(Fp - B), nrm(Fp - C)
chkv("O7 FD = xz/(x+z)", (1e-6 - np.abs(nrm(D7 - Fp) - xF*zF/(xF + zF))/(xF + zF))[ok7])
close("O7 equality equilateral", (b + c - 4*nrm(D7 - E7))[-3], 0)
# O8 Bulgaria TST 2008: max(PA,PB,PC) >= sqrt(pa^2+pb^2+pc^2); equality right triangle, P = midpoint of hypotenuse
mx = np.maximum(np.maximum(Ra, Rb), Rc)
chkv("O8 BulTST2008 interior", (mx**2 - (pa**2 + pb**2 + pc**2))/mx**2)
# boundary points
tb = rng.uniform(0, 1, len(a)); Pb = B + tb[:, None]*(C - B)
mxb = np.maximum(np.maximum(nrm(Pb - A), nrm(Pb - B)), nrm(Pb - C))
chkv("O8 boundary", (mxb**2 - (dline(Pb, B, C)**2 + dline(Pb, C, A)**2 + dline(Pb, A, B)**2))/mxb**2)
# equality: 3-4-5 right triangle (row -2), midpoint of hypotenuse
i = -2; Arr = np.vstack([A[i], B[i], C[i]])
hyp = np.argmax([a[i], b[i], c[i]]); ends = [(1, 2), (2, 0), (0, 1)][hyp]
Mh = ((Arr[ends[0]] + Arr[ends[1]])/2)[None, :]
vals = [nrm(Mh - Arr[[j]])[0] for j in range(3)]
dsq = dline(Mh, B[[i]], C[[i]])**2 + dline(Mh, C[[i]], A[[i]])**2 + dline(Mh, A[[i]], B[[i]])**2
close("O8 equality at midpoint of hypotenuse", max(vals)**2, dsq[0])
th1, th2 = sp.symbols('th1 th2')
ident("O8 identity: sum sin^2 + 2 prod sin = 1 when sum = pi/2",
      sp.expand_trig(sp.sin(th1)**2 + sp.sin(th2)**2 + sp.sin(sp.pi/2 - th1 - th2)**2 + 2*sp.sin(th1)*sp.sin(th2)*sp.sin(sp.pi/2 - th1 - th2) - 1))
finish()
