import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section 3 (medians, bisectors, Leibniz): c3leibniz-01 .. 20

T = triangles(60000)
k = 20000
ob = np.column_stack([np.ones(k), rng.uniform(0.01, 0.7, k), rng.uniform(0.01, 0.7, k)])
ob = ob[ob[:, 1] + ob[:, 2] > 1.0001]
T = np.vstack([T, ob])
a, b, c = T.T
s = (a+b+c)/2; x, y, z = s-a, s-b, s-c
D = np.sqrt(s*x*y*z); R = a*b*c/(4*D); r = D/s
A = np.arccos(np.clip((b*b+c*c-a*a)/(2*b*c), -1, 1)); B = np.arccos(np.clip((c*c+a*a-b*b)/(2*c*a), -1, 1)); C = np.pi - A - B
u = (a*a + c*c - b*b)/(2*a); v = np.sqrt(np.maximum(c*c - u*u, 0))
PA_, PB_, PC_ = np.stack([u, v], 1), np.zeros((len(a), 2)), np.stack([a, 0*a], 1)
G = (PA_ + PB_ + PC_)/3
O = np.stack([a/2, (u*u + v*v - a*u)/(2*v)], 1)
I = (a[:, None]*PA_ + b[:, None]*PB_ + c[:, None]*PC_)/(2*s)[:, None]
ma = np.sqrt(2*b*b+2*c*c-a*a)/2; mb = np.sqrt(2*c*c+2*a*a-b*b)/2; mc = np.sqrt(2*a*a+2*b*b-c*c)/2
wa = np.sqrt(b*c*(1 - a*a/(b+c)**2)); wb = np.sqrt(c*a*(1 - b*b/(c+a)**2)); wc = np.sqrt(a*b*(1 - c*c/(a+b)**2))
m = r/R > 1e-4      # exclude extremely flat samples where coordinates lose precision
nm = lambda V: np.sqrt((V**2).sum(1))
def allge(name, v, tol=1e-9): true(name, (v > -tol).all(), f"min={v.min():.3e}")
def rnd_points(n): return rng.normal(0, 3, (n, 2))
true("samples include obtuse triangles", (np.maximum(np.maximum(A, B), C) > np.pi/2).sum() > 5000)
true("samples include near-degenerate ones", (r/R < 1e-3).sum() > 50)

# Lagrange's lemma, symbolic
px, py, ax, ay, bx, by, cx, cy, l1, l2 = sp.symbols('px py ax ay bx by cx cy l1 l2', real=True)
l3 = 1 - l1 - l2
Xx, Xy = l1*ax + l2*bx + l3*cx, l1*ay + l2*by + l3*cy
d2 = lambda Ux, Uy, Vx, Vy: (Ux-Vx)**2 + (Uy-Vy)**2
ident("Lagrange's lemma (any real weights)", l1*d2(px,py,ax,ay) + l2*d2(px,py,bx,by) + l3*d2(px,py,cx,cy)
      - d2(px,py,Xx,Xy) - (l1*l2*d2(ax,ay,bx,by) + l1*l3*d2(ax,ay,cx,cy) + l2*l3*d2(bx,by,cx,cy)))
# 01 testbed
P = rnd_points(len(a)); P = P*np.maximum(a, 1)[:, None]
X1 = (2*PA_ + PB_ + PC_)/4
f1 = 2*nm(P-PA_)**2 + nm(P-PB_)**2 + nm(P-PC_)**2
fX = 2*nm(X1-PA_)**2 + nm(X1-PB_)**2 + nm(X1-PC_)**2
true("T01 min value at X = m_a^2 + a^2/2", (np.abs(fX - ma*ma - a*a/2)/(a*a+b*b+c*c)).max() < 1e-8)
allge("T01 2PA^2+PB^2+PC^2 >= m_a^2+a^2/2", (f1 - ma*ma - a*a/2)/(a*a+b*b+c*c))
true("T01 X is the midpoint of AM_a", (nm(X1 - (PA_ + (PB_+PC_)/2)/2)/a).max() < 1e-12)
Xp = PA_ + PB_ - PC_
fp = nm(P-PA_)**2 + nm(P-PB_)**2 - nm(P-PC_)**2
true("T01 var weights (1,1,-1)", (np.abs(fp - nm(P-Xp)**2 - (c*c - a*a - b*b))/(nm(P)**2 + a*a+b*b+c*c)).max() < 1e-8)
# 02
foot = np.stack([G[:, 0], 0*a], 1)    # BC is the x-axis
f2 = nm(foot-PA_)**2 + nm(foot-PB_)**2 + nm(foot-PC_)**2
true("T02 min on BC = (h_a^2 + sum a^2)/3", (np.abs(f2 - ((2*D/a)**2 + a*a+b*b+c*c)/3)/(a*a+b*b+c*c)).max() < 1e-8)
tline = rng.uniform(-5, 5, len(a))*a; Pl = np.stack([tline, 0*a], 1)
allge("T02 any point of BC is not better", (nm(Pl-PA_)**2 + nm(Pl-PB_)**2 + nm(Pl-PC_)**2 - f2)/(a*a+b*b+c*c))
# 03
OG = nm(O - G)
th = rng.uniform(0, 2*np.pi, len(a)); Pc = O + R[:, None]*np.stack([np.cos(th), np.sin(th)], 1)
f3 = nm(Pc-PA_)**2 + nm(Pc-PB_)**2 + nm(Pc-PC_)**2
true("T03 OG^2 = R^2 - sum a^2/9", (np.abs(OG**2 - R*R + (a*a+b*b+c*c)/9)/(R*R))[m].max() < 1e-7)
allge("T03 lower 6R(R-OG)", ((f3 - 6*R*(R - OG))/(R*R))[m], 1e-7)
allge("T03 upper 6R(R+OG)", ((6*R*(R + OG) - f3)/(R*R))[m], 1e-7)
ug = (G - O)/np.maximum(OG, 1e-300)[:, None]; Pfar = O - R[:, None]*ug; Pnear = O + R[:, None]*ug
mm = m & (OG > 1e-3*R)
true("T03 bounds attained on the diameter through G",
     (np.abs(nm(Pfar-PA_)**2+nm(Pfar-PB_)**2+nm(Pfar-PC_)**2 - 6*R*(R+OG))/(R*R))[mm].max() < 1e-6 and
     (np.abs(nm(Pnear-PA_)**2+nm(Pnear-PB_)**2+nm(Pnear-PC_)**2 - 6*R*(R-OG))/(R*R))[mm].max() < 1e-6)
# 04
for n in (3, 4, 5, 7, 12):
    rad = np.sqrt(rng.uniform(0, 1, (20000, n))); ang = rng.uniform(0, 2*np.pi, (20000, n))
    Px, Py = rad*np.cos(ang), rad*np.sin(ang)
    tot = sum(((Px[:, i]-Px[:, j])**2 + (Py[:, i]-Py[:, j])**2) for i in range(n) for j in range(i+1, n))
    allge(f"T04 n={n}: sum_(i<j) A_iA_j^2 <= n^2 R^2", n*n - tot)
    reg = np.exp(2j*np.pi*np.arange(n)/n)
    close(f"T04 n={n}: regular polygon attains n^2R^2", sum(abs(reg[i]-reg[j])**2 for i in range(n) for j in range(i+1, n)), n*n)
# 05 testbed
uu = (PB_+PC_)/2 - PA_; vv = (PC_+PA_)/2 - PB_; ww = (PA_+PB_)/2 - PC_
true("T05 median vectors sum to zero", (nm(uu+vv+ww)/a).max() < 1e-12)
Tm = 0.5*np.abs(uu[:, 0]*vv[:, 1] - uu[:, 1]*vv[:, 0])
true("T05 area of median triangle = 3/4 Delta", (np.abs(Tm - 0.75*D)/np.maximum(D, 1e-300))[m].max() < 1e-7)
a2, b2, c2 = sp.symbols('a2 b2 c2', positive=True)
M2 = [(2*b2+2*c2-a2)/4, (2*c2+2*a2-b2)/4, (2*a2+2*b2-c2)/4]
ident("T05 medians of T_m are 3/4 of the sides", (2*M2[1]+2*M2[2]-M2[0])/4 - sp.Rational(9, 16)*a2)
H16 = lambda p2, q2, r2: 2*(p2*q2+q2*r2+r2*p2) - (p2**2+q2**2+r2**2)
ident("T05 16 Delta_m^2 = (9/16) 16 Delta^2", H16(*M2) - sp.Rational(9, 16)*H16(a2, b2, c2))
allge("T05 sum m_a m_b >= 3 sqrt3 Delta", (ma*mb + mb*mc + mc*ma - 3*np.sqrt(3)*D)/(a*a+b*b+c*c))
close("T05 equilateral 9/4", 3*0.75, 3*np.sqrt(3)*np.sqrt(3)/4)
allge("T05 var sum m_a^2 >= 3sqrt3 Delta", (ma*ma+mb*mb+mc*mc - 3*np.sqrt(3)*D)/(a*a+b*b+c*c))
close("T05 figure: |AM_a|, |BM_b|, |CM_c|", np.sqrt(20)+np.sqrt(29)+np.sqrt(17), np.hypot(4,2)+np.hypot(-5,2)+np.hypot(1,-4))
# 06
true("T06 m_b^2 - m_a^2 = 3/4 (a^2-b^2)", (np.abs(mb*mb - ma*ma - 0.75*(a*a-b*b))/(a*a+b*b)).max() < 1e-9)
true("T06 m_a < m_b iff a > b", (((ma < mb) == (a > b)) | (np.abs(a-b) < 1e-9*a)).all())
# 07 perpendicular medians: B=(-1,0), C=(1,0), G on the unit circle, A=3G
th = rng.uniform(0.001, np.pi-0.001, 100000)
Ax, Ay = 3*np.cos(th), 3*np.sin(th)
a7 = 2*np.ones_like(th); b7 = np.hypot(Ax-1, Ay); c7 = np.hypot(Ax+1, Ay); D7 = Ay   # area = 1/2 * 2 * Ay
cotB = (a7**2 + c7**2 - b7**2)/(4*D7); cotC = (a7**2 + b7**2 - c7**2)/(4*D7)
Gv = np.stack([Ax/3, Ay/3], 1)
true("T07 construction: BG perpendicular to CG", np.abs((Gv[:, 0]+1)*(Gv[:, 0]-1) + Gv[:, 1]**2).max() < 1e-12)
true("T07 b^2 + c^2 = 5a^2", np.abs(b7**2 + c7**2 - 5*a7**2).max() < 1e-9)
allge("T07 cot B + cot C >= 2/3", cotB + cotC - 2/3)
close("T07 equality at b=c (theta=pi/2)", (lambda Ay: (4 + 10 - 10)/(4*Ay)*2)(3.0), 2/3)
true("T07 cot B + cot C = a/h_a", np.abs(cotB + cotC - a7/(2*D7/a7)).max() < 1e-9)
# 08
S8 = ma + mb + mc
nob = np.maximum(np.maximum(A, B), C) <= np.pi/2
allge("T08 non-obtuse: sum m_a <= 4R + r", ((4*R + r - S8)/R)[nob])
allge("T08 m_a <= R + R cos A (non-obtuse)", ((R + R*np.cos(A) - ma)/R)[nob])
allge("T08 numerical evidence (not proved in text): obtuse samples", ((4*R + r - S8)/R)[~nob])
allge("T08 4R + r <= 9R/2", 4.5*R - 4*R - r)
obA = (A > np.pi/2) & m
true("T08 obtuse: OM_a = -R cos A", (np.abs(nm(O - (PB_+PC_)/2) + R*np.cos(A))/R)[obA].max() < 1e-6)
# 09 testbed
allge("T09 b > c implies w_b < w_c", np.where(b > c*(1+1e-9), wc - wb, 0)/a)
allge("T09 b < c implies w_b > w_c", np.where(b < c*(1-1e-9), wb - wc, 0)/a)
true("T09 w_a^2 = 4bc s(s-a)/(b+c)^2", (np.abs(wa**2 - 4*b*c*s*x/(b+c)**2)/(b*c)).max() < 1e-9)
allge("T09 b/(c+a) > c/(a+b) when b > c", np.where(b > c, b/(c+a) - c/(a+b), 0))
# 10
allge("T10 sum w_a w_b <= s^2", (s*s - wa*wb - wb*wc - wc*wa)/(s*s))
allge("T10 w_a <= sqrt(s(s-a))", (np.sqrt(s*x) - wa)/s)
# 11
allge("T11 w_a <= (a/2) cot(A/2)", (a/2/np.tan(A/2) - wa)/a)
Ai = rng.uniform(0.05, 3.0, 1000); close("T11 equality for b=c", np.max(np.abs((lambda bb: 2*bb*bb*np.cos(Ai/2)/(2*bb))(1/(2*np.sin(Ai/2))) - 0.5/np.tan(Ai/2))), 0)
# 12
allge("T12 sum 1/w_a >= (2/sqrt3) sum 1/a", (1/wa + 1/wb + 1/wc - 2/np.sqrt(3)*(1/a + 1/b + 1/c))*a)
close("T12 equilateral equality", 3/(np.sqrt(3)/2), 2/np.sqrt(3)*3)
true("T12 1/w_a = (1/b+1/c) sec(A/2) / 2", (np.abs(1/wa - (1/b + 1/c)/(2*np.cos(A/2)))*wa)[m].max() < 1e-7)
# 13 testbed
S = a*a + b*b + c*c
K = (a[:, None]**2*PA_ + b[:, None]**2*PB_ + c[:, None]**2*PC_)/S[:, None]
f13 = a*a*nm(P-PA_)**2 + b*b*nm(P-PB_)**2 + c*c*nm(P-PC_)**2
allge("T13 sum a^2 PA^2 >= 3a^2b^2c^2/S", (f13 - 3*(a*b*c)**2/S)/(S*S))
fK = a*a*nm(K-PA_)**2 + b*b*nm(K-PB_)**2 + c*c*nm(K-PC_)**2
true("T13 equality at K", (np.abs(fK - 3*(a*b*c)**2/S)/(S*S)).max() < 1e-9)
true("T13 OK^2 = R^2 - 3a^2b^2c^2/S^2", (np.abs(nm(O-K)**2 - R*R + 3*(a*b*c)**2/S**2)/(R*R))[m].max() < 1e-6)
true("T13 abc = 4 R Delta", (np.abs(a*b*c - 4*R*D)/(a*b*c)).max() < 1e-9)
# 14 excentre
Ia = (-a[:, None]*PA_ + b[:, None]*PB_ + c[:, None]*PC_)/(b+c-a)[:, None]
ra, rb, rc = D/x, D/y, D/z
dBC = np.abs(Ia[:, 1])                     # distance to BC (x-axis)
true("T14 I_a is at distance r_a from BC", (np.abs(dBC - ra)/ra)[m].max() < 1e-6)
true("T14 OI_a^2 = R^2 + 2R r_a", (np.abs(nm(O-Ia)**2 - R*R - 2*R*ra)/(R*R + R*ra))[m].max() < 1e-6)
ident("T14 pair sum", (-sp.Symbol('a')*sp.Symbol('b')*sp.Symbol('c')**2 - sp.Symbol('a')*sp.Symbol('c')*sp.Symbol('b')**2 + sp.Symbol('b')*sp.Symbol('c')*sp.Symbol('a')**2)
      - sp.Symbol('a')*sp.Symbol('b')*sp.Symbol('c')*(sp.Symbol('a') - sp.Symbol('b') - sp.Symbol('c')))
tot14 = R*R - 2*R*r + 3*R*R + 2*R*(ra + rb + rc)
true("T14 OI^2 + sum OI_a^2 = 12R^2", (np.abs(tot14 - 12*R*R)/(R*R)).max() < 1e-7)
true("T14 coordinates: OI^2 = R^2 - 2Rr", (np.abs(nm(O-I)**2 - R*R + 2*R*r)/(R*R))[m].max() < 1e-6)
S14 = 3*R*R + 2*R*(ra+rb+rc)
true("T14 11R^2 < sum OI_a^2 <= 12R^2", ((S14 > 11*R*R) & (S14 <= 12*R*R*(1+1e-9))).all())
# 15
f15 = nm(P-PA_)**2/a + nm(P-PB_)**2/b + nm(P-PC_)**2/c
allge("T15 sum PA^2/a >= sum a^3 / sum ab", (f15 - (a**3+b**3+c**3)/(a*b+b*c+c*a))/(a+b+c))
X15 = (PA_/a[:, None] + PB_/b[:, None] + PC_/c[:, None])/(1/a+1/b+1/c)[:, None]
true("T15 equality at the weighted centre", (np.abs(nm(X15-PA_)**2/a + nm(X15-PB_)**2/b + nm(X15-PC_)**2/c - (a**3+b**3+c**3)/(a*b+b*c+c*a))/(a+b+c)).max() < 1e-9)
chk("T15 sum a^3/sum ab >= sum a/3", lambda a,b,c: (a**3+b**3+c**3)/(a*b+b*c+c*a) - (a+b+c)/3, pos3())
# 16
th = rng.uniform(0, 2*np.pi, len(a)); Pi = I + r[:, None]*np.stack([np.cos(th), np.sin(th)], 1)
f16 = a*nm(Pi-PA_)**2 + b*nm(Pi-PB_)**2 + c*nm(Pi-PC_)**2
true("T16 constant abc + 2 s r^2 on the incircle", (np.abs(f16 - a*b*c - 2*s*r*r)/(a*b*c))[m].max() < 1e-6)
# 17 decoy
A17, B17, C17 = np.array([0, 1.0]), np.array([-3, 0.0]), np.array([3, 0.0]); G17 = (A17+B17+C17)/3
sG = sum(np.linalg.norm(G17 - V) for V in (A17, B17, C17)); sA = sum(np.linalg.norm(A17 - V) for V in (A17, B17, C17))
true("T17 counterexample: P=A beats G", sA < sG, f"{sA:.4f} < {sG:.4f}")
close("T17 GA+GB+GC = 2/3 + 2 sqrt82/3", sG, 2/3 + 2*np.sqrt(82)/3); close("T17 AB+AC = 2 sqrt10", sA, 2*np.sqrt(10))
eA = (G - PA_)/nm(G - PA_)[:, None]; eB = (G - PB_)/nm(G - PB_)[:, None]; eC = (G - PC_)/nm(G - PC_)[:, None]
grad = nm(eA + eB + eC); noneq = (np.abs(a-b) + np.abs(b-c) > 1e-3*a) & m
true("T17 gradient at G non-zero for non-equilateral triangles", (grad[noneq] > 0).all())
ang = 2*np.pi/3*np.arange(3); E3 = np.stack([np.cos(ang), np.sin(ang)], 1)
true("T17 equilateral: unit vectors from vertices to G sum to zero", np.linalg.norm(E3.sum(0)) < 1e-12)
# 18  IH <= 2 OI
Hc = PA_ + PB_ + PC_ - 2*O
OI2c, IH2c = nm(O-I)**2, nm(Hc-I)**2
true("T18 coordinates: IH^2 = 4R^2+4Rr+3r^2-s^2", (np.abs(IH2c - (4*R*R + 4*R*r + 3*r*r - s*s))/(R*R))[m].max() < 1e-6)
IH2 = 4*R*R + 4*R*r + 3*r*r - s*s; OI2 = R*R - 2*R*r
allge("T18 4 OI^2 - IH^2 >= 4r(R-2r) >= 0", ((4*OI2 - IH2 - 4*r*(R - 2*r))/(R*R)))
ident("T18 4OI^2 - IH^2 = s^2 - 12Rr - 3r^2", 4*(sp.Symbol('R')**2 - 2*sp.Symbol('R')*sp.Symbol('r')) - (4*sp.Symbol('R')**2 + 4*sp.Symbol('R')*sp.Symbol('r') + 3*sp.Symbol('r')**2 - sp.Symbol('s')**2) - (sp.Symbol('s')**2 - 12*sp.Symbol('R')*sp.Symbol('r') - 3*sp.Symbol('r')**2))
allge("T18 IH <= 2 OI", (2*np.sqrt(np.maximum(OI2, 0)) - np.sqrt(np.maximum(IH2, 0)))/R, 1e-6)
for eps in (1e-3, 1e-5):
    aa, bb, cc = 2 - eps, 1.0, 1.0; ss_ = (aa+bb+cc)/2; DD = np.sqrt(ss_*(ss_-aa)*(ss_-bb)*(ss_-cc)); RR = aa*bb*cc/(4*DD); rr = DD/ss_
    true(f"T18 ratio IH^2/OI^2 near 4 at flat (2-{eps},1,1)", abs((4*RR*RR + 4*RR*rr + 3*rr*rr - ss_*ss_)/(RR*RR - 2*RR*rr) - 4) < 50*eps, f"{(4*RR*RR + 4*RR*rr + 3*rr*rr - ss_*ss_)/(RR*RR - 2*RR*rr):.6f}")
# 19
p, q = rng.uniform(0.1, 5, 1000), rng.uniform(0.1, 5, 1000)
Pr = rng.normal(0, 3, (1000, 2))
V = [np.stack([0*p, 0*p], 1), np.stack([p, 0*p], 1), np.stack([p, q], 1), np.stack([0*p, q], 1)]
f19 = sum(nm(Pr - W)**2 for W in V); fc = sum(nm(np.stack([p/2, q/2], 1) - W)**2 for W in V)
allge("T19 sum >= p^2 + q^2", f19 - p*p - q*q); true("T19 equality at the centre", np.abs(fc - p*p - q*q).max() < 1e-9)
# 20
f20 = nm(P-PA_)*nm(G-PA_) + nm(P-PB_)*nm(G-PB_) + nm(P-PC_)*nm(G-PC_)
allge("T20 sum PA.GA >= sum a^2/3", (f20 - S/3)/S)
true("T20 sum GA^2 = S/3", (np.abs(nm(G-PA_)**2 + nm(G-PB_)**2 + nm(G-PC_)**2 - S/3)/S).max() < 1e-9)
Pn = G + 1e-3*a[:, None]*rng.normal(0, 1, (len(a), 2))
f20n = nm(Pn-PA_)*nm(G-PA_) + nm(Pn-PB_)*nm(G-PB_) + nm(Pn-PC_)*nm(G-PC_)
true("T20 strict near G (P != G)", ((f20n - S/3)/S > 0)[m].mean() > 0.999)

# ---- Olympiad problems o1..o12 ----
def rel(u, w): return np.abs(u - w) / np.maximum(1, np.abs(w))
S2 = a*a + b*b + c*c
ha, hb, hc = 2*D/a, 2*D/b, 2*D/c
acute = np.maximum(np.maximum(A, B), C) < np.pi/2
H_ = PA_ + PB_ + PC_ - 2*O
# o1 APMO 1994
true("O1 OH^2 = 9R^2 - sum a^2", (np.abs(nm(H_ - O)**2 - (9*R*R - S2))/R**2)[m].max() < 1e-7)
true("O1 OH < 3R", (nm(H_ - O) < 3*R)[m].all())
th = np.array([0, 1e-3, 2e-3]); Pc = np.stack([np.cos(th), np.sin(th)], 1)
close("O1 crowded vertices: OH -> 3R", np.linalg.norm(Pc.sum(0)), 3, tol=1e-5)
# o2 India RMO 1996
allge("O2 (b+c)^2 >= a^2 + 4h_a^2", ((b+c)**2 - a*a - 4*ha*ha)/(b+c)**2)
true("O2 (b+c)^2 - a^2 = 4s(s-a)", rel((b+c)**2 - a*a, 4*s*x).max() < 1e-9)
# o3 Germany TST 2002 (scale to perimeter 6)
k3 = 6/(2*s)
allge("O3 sum 1/w^2 >= 1 at perimeter 6", 1/(k3*wa)**2 + 1/(k3*wb)**2 + 1/(k3*wc)**2 - 1)
allge("O3 w_a^2 <= s(s-a)", (s*x - wa*wa)/(s*s))
close("O3 equilateral side 2", 3/(math.sqrt(3))**2, 1)
# o4 Macedonia 2000
allge("O4 sum (a^2+b^2)/m_c <= 6D", (12*R - ((a*a+b*b)/mc + (b*b+c*c)/ma + (c*c+a*a)/mb))/R)
allge("O4 m_c >= (a^2+b^2)/(4R)", (mc - (a*a + b*b)/(4*R))/mc)
close("O4 equilateral equality", 3*2/(math.sqrt(3)/2), 6*2/math.sqrt(3))
# o5 JBMO SL 2006 (acute)
L5 = ma**2/(b*b+c*c-a*a) + mb**2/(c*c+a*a-b*b) + mc**2/(a*a+b*b-c*c)
true("O5 acute: sum >= 9/4", (L5[acute] >= 9/4 - 1e-9).all(), f"min={L5[acute].min():.6f}")
uu, vv, ww = sp.symbols('u v w', positive=True)
ident("O5 4m_a^2 = 2u + (v+w)/2", (2*(( uu+ww)/2) + 2*((uu+vv)/2) - (vv+ww)/2) - (2*uu + (vv+ww)/2))
true("O5 fails without acuteness (some obtuse sum < 9/4)", (L5[~acute] < 9/4).any())
# o6 Moldova TST 2003
allge("O6 sum w_a w_b <= s sqrt(3r^2+12Rr)", (s*np.sqrt(3*r*r + 12*R*r) - (wa*wb + wb*wc + wc*wa))/(s*s))
allge("O6 sharpens T10: 3r^2+12Rr <= s^2", (s*s - 3*r*r - 12*R*r)/(s*s))
# o7 Baltic Way 1995
hmax = np.maximum(np.maximum(ha, hb), hc); mmin = np.minimum(np.minimum(ma, mb), mc)
allge("O7 h_max <= 2 m_min", (2*mmin - hmax)/hmax)
Ae, Be, Ce = np.array([-1., 2.]), np.array([1., 0.]), np.array([0., 0.])
ae, be, ce = np.linalg.norm(Be-Ce), np.linalg.norm(Ce-Ae), np.linalg.norm(Ae-Be)
De = abs(np.cross(np.r_[Be-Ae, 0], np.r_[Ce-Ae, 0])[2])/2
mae = np.linalg.norm(Ae-(Be+Ce)/2); mbe = np.linalg.norm(Be-(Ce+Ae)/2); mce = np.linalg.norm(Ce-(Ae+Be)/2)
close("O7 example: max h / min m = 2", max(2*De/ae, 2*De/be, 2*De/ce)/min(mae, mbe, mce), 2)
close("O7 example m_a = 5/2", mae, 2.5); close("O7 example m_b = sqrt13/2", mbe, math.sqrt(13)/2)
# o8 Germany TST 2007 AIMO 5
Pq = rnd_points(len(a))*np.maximum(a, 1)[:, None]
w8 = np.stack([np.sin(2*A), np.sin(2*B), np.sin(2*C)], 1)
L8 = w8[:, 0]*nm(Pq-PA_)**2 + w8[:, 1]*nm(Pq-PB_)**2 + w8[:, 2]*nm(Pq-PC_)**2
true("O8 sum sin2A A = (sum sin2A) O", (nm(w8[:, :1]*PA_ + w8[:, 1:2]*PB_ + w8[:, 2:]*PC_ - w8.sum(1)[:, None]*O)/(a+b+c))[m].max() < 1e-7)
allge("O8 sum PA^2 sin2A >= 2 Delta (all triangles)", ((L8 - 2*D)/S2)[m])
true("O8 value W(OP^2+R^2)", (np.abs(L8 - w8.sum(1)*(nm(Pq-O)**2 + R*R))/S2)[m].max() < 1e-6)
true("O8 W R^2 = 2 Delta", rel(w8.sum(1)*R*R, 2*D)[m].max() < 1e-7)
true("O8 includes obtuse (negative weight)", (w8.min(1) < 0).sum() > 1000)
# o9 Romania District 2007: for random directions, the best parallel line passes through I
phi = rng.uniform(0, np.pi, len(a)); nv = np.stack([np.cos(phi), np.sin(phi)], 1)
proj = lambda Pt: (nv*Pt).sum(1)
def E9(t): return a*(proj(PA_) - t)**2 + b*(proj(PB_) - t)**2 + c*(proj(PC_) - t)**2
t0 = proj(I); dt = rng.normal(0, 1, len(a))*a
allge("O9 E(line through I) <= E(parallel line)", (E9(t0 + dt) - E9(t0))/(a*S2))
true("O9 E(t) - E(t_I) = 2s (t - t_I)^2", (np.abs(E9(t0 + dt) - E9(t0) - 2*s*dt**2)/(a*S2)).max() < 1e-7)
# o10 Vietnam 1991
GA, GB, GC = nm(G-PA_), nm(G-PB_), nm(G-PC_)
pw = R*R - nm(G-O)**2
true("O10 power of G = sum a^2/9", (np.abs(pw - S2/9)/S2)[m].max() < 1e-8)
Lv = GA/pw + GB/pw + GC/pw
true("O10 sum 1/GD = 6 sum m_a / sum a^2", rel(Lv, 6*(ma+mb+mc)/S2)[m].max() < 1e-6)
allge("O10 lower 3/R", ((Lv - 3/R)*R)[m])
allge("O10 upper sqrt3 sum 1/a", ((np.sqrt(3)*(1/a + 1/b + 1/c) - Lv)*R)[m])
# check D really on the circle
Dpt = PA_ + (G - PA_)*((GA + pw/GA)/GA)[:, None]
true("O10 D on the circumcircle", (np.abs(nm(Dpt - O) - R)/R)[m].max() < 1e-7)
# o11 Germany TST 2007 AIMO 6
big = (a >= b) & (a >= c)
allge("O11 a max: R/(2r) >= m_a/h_a", (R/(2*r) - ma/ha)[big])
allge("O11 reduced: s(b^2+c^2) >= a(2b^2+2c^2-a^2)", ((s*(b*b+c*c) - a*(2*b*b + 2*c*c - a*a))/a**3)[big])
aw, ww_ = sp.symbols('a w', positive=True)
ident("O11 edge polynomial", 2*aw**3 - (2*aw - ww_)*(aw**2 + ww_**2) - ww_*(aw - ww_)**2)
true("O11 the reduced polynomial needs a largest", ((s*(b*b+c*c) - a*(2*b*b + 2*c*c - a*a)) < 0)[~big].any())
# o12 Czech-Slovak 2008
q12 = (a + ma)/(b + mb)
true("O12 2/3 < ratio < 3/2", ((q12 > 2/3) & (q12 < 3/2)).all(), f"[{q12.min():.6f},{q12.max():.6f}]")
allge("O12 m_b <= 3a/4 + m_a/2", (3*a/4 + ma/2 - mb)/(a+b+c))
for eps in [1e-2, 1e-4]:
    mae_, mbe_ = math.sqrt(4 - eps*eps)/2, math.sqrt(1 + 2*eps*eps)/2
    close(f"O12 limit eps={eps}", (eps + mae_)/(1 + mbe_), 2/3, tol=2*eps)

finish()
