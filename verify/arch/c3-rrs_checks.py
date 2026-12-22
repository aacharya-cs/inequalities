import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section "The R, r, s Method" (c3-rrs).
def tdata(T):
    a, b, c = T.T; s = (a+b+c)/2; x, y, z = s-a, s-b, s-c
    D = np.sqrt(s*x*y*z); r = D/s; R = a*b*c/(4*D)
    A = np.arccos(np.clip((b*b+c*c-a*a)/(2*b*c), -1, 1)); B = np.arccos(np.clip((c*c+a*a-b*b)/(2*c*a), -1, 1)); C = math.pi-A-B
    ra, rb, rc = D/x, D/y, D/z; ha, hb, hc = 2*D/a, 2*D/b, 2*D/c
    return dict(a=a, b=b, c=c, s=s, x=x, y=y, z=z, D=D, r=r, R=R, A=A, B=B, C=C, ra=ra, rb=rb, rc=rc, ha=ha, hb=hb, hc=hc)
T = triangles()
# near-degenerate blocks: flat (x->0) and needle (a->0, b=c)
Q = pos3(40000); Q[:, 0] *= 1e-4; T2 = np.column_stack([Q[:,1]+Q[:,2], Q[:,2]+Q[:,0], Q[:,0]+Q[:,1]])
Q = pos3(40000); Q[:, 1] = Q[:, 2] = 1e-3 * Q[:, 0]; T3 = np.column_stack([Q[:,1]+Q[:,2], Q[:,2]+Q[:,0], Q[:,0]+Q[:,1]])
T = np.vstack([T, T2, T3, [[1, 1, 1], [2, 2, 3], [3, 4, 5]]])
d = tdata(T); a, b, c, s, r, R = d['a'], d['b'], d['c'], d['s'], d['r'], d['R']
U = 4*R*R + 4*R*r + 3*r*r; G = 16*R*r - 5*r*r
def chkv(name, v, tol=1e-9):
    v = np.asarray(v, float); v = v[np.isfinite(v)]; sc = max(1.0, np.abs(v).max()*1e-7)
    true(name, v.min() >= -tol*sc, f"min={v.min():.3e}")
chkv("Gerretsen lower (sanity)", s*s - G); chkv("Gerretsen upper (sanity)", U - s*s)
Rs, rs, ss, u, t, k = sp.symbols('R r s u t k', positive=True)
Us = 4*Rs**2 + 4*Rs*rs + 3*rs**2; Gs = 16*Rs*rs - 5*rs**2

# ---- T01 sum h_a <= 2R+5r ; lower 10r - 2r^2/R >= 9r
H = d['ha'] + d['hb'] + d['hc']
chkv("T01 identity sum h_a", -np.abs(H - (s*s + r*r + 4*R*r)/(2*R)) + 1e-9*H)
chkv("T01 sum h_a <= 2R+5r", (2*R + 5*r) - H)
chkv("T01 sum h_a >= 10r-2r^2/R", H - (10*r - 2*r*r/R))
ident("T01 Gerretsen end", (Us + rs**2 + 4*Rs*rs)/(2*Rs) - (2*Rs + 4*rs + 2*rs**2/Rs))
close("T01 equality equilateral", (2*R+5*r-H)[-3], 0)
# ---- T02 sum r_a^2 >= 8R^2-5r^2 >= 27 r^2
S2 = d['ra']**2 + d['rb']**2 + d['rc']**2
chkv("T02 identity", 1e-9*S2 - np.abs(S2 - ((4*R+r)**2 - 2*s*s)))
chkv("T02 >= 8R^2-5r^2", S2 - (8*R*R - 5*r*r)); chkv("T02 8R^2-5r^2 >= 27r^2", 8*R*R - 32*r*r)
ident("T02 Gerretsen end", (4*Rs+rs)**2 - 2*Us - (8*Rs**2 - 5*rs**2))
# ---- T03
S3 = a*a/(b*c) + b*b/(c*a) + c*c/(a*b)
chkv("T03 identity", 1e-9*S3 - np.abs(S3 - (s*s - 3*r*r - 6*R*r)/(2*R*r)))
chkv("T03 upper 2R/r-1", 2*R/r - 1 - S3); chkv("T03 lower 5-4r/R", S3 - (5 - 4*r/R))
ident("T03 ends", (Us - 3*rs**2 - 6*Rs*rs)/(2*Rs*rs) - (2*Rs/rs - 1)); ident("T03 lower end", (Gs - 3*rs**2 - 6*Rs*rs)/(2*Rs*rs) - (5 - 4*rs/Rs))
# ---- T04
D_ = d['D']; sA, sB, sC = 2*D_/(b*c), 2*D_/(c*a), 2*D_/(a*b)
S4 = (sB+sC)/sA + (sC+sA)/sB + (sA+sB)/sC
chkv("T04 identity", 1e-7 - np.abs(S4 - ((s*s + r*r + 4*R*r)/(2*R*r) - 3))/S4)
chkv("T04 upper", 2*R/r + 1 + 2*r/R - S4); chkv("T04 lower 7-2r/R", S4 - (7 - 2*r/R)); chkv("T04 7-2r/R>=6", 1 - 2*r/R)
ident("T04 upper end", (Us + rs**2 + 4*Rs*rs)/(2*Rs*rs) - 3 - (2*Rs/rs + 1 + 2*rs/Rs))
# ---- T05 Nesbitt chain
N5 = a/(b+c) + b/(c+a) + c/(a+b)
chkv("T05 identity", 1e-9 - np.abs(N5 - 2*(s*s - r*r - R*r)/(s*s + r*r + 2*R*r)))
lo = (15*R - 6*r)/(9*R - 2*r); hi = 2 - r*(3*R + 2*r)/(2*R*R + 3*R*r + 2*r*r)
chkv("T05 3/2 <= lo", lo - 1.5); chkv("T05 lo <= sum", N5 - lo); chkv("T05 sum <= hi", hi - N5); chkv("T05 hi < 2", 2 - hi)
ident("T05 prod(b+c)", (2*ss)**3 - (2*ss)**2*(2*ss) + (2*ss)*(ss**2 + rs**2 + 4*Rs*rs) - 4*Rs*rs*ss - 2*ss*(ss**2 + rs**2 + 2*Rs*rs))
ident("T05 numerator", 2*ss*(ss**2 - 3*rs**2 - 6*Rs*rs) + 2*ss*(ss**2 + rs**2 + 4*Rs*rs) - 4*ss*(ss**2 - rs**2 - Rs*rs))
ident("T05 upper end", 2*(Us - rs**2 - Rs*rs)/(Us + rs**2 + 2*Rs*rs) - (2 - rs*(3*Rs + 2*rs)/(2*Rs**2 + 3*Rs*rs + 2*rs**2)))
ident("T05 lower end", 2*(Gs - rs**2 - Rs*rs)/(Gs + rs**2 + 2*Rs*rs) - (15*Rs - 6*rs)/(9*Rs - 2*rs))
# ---- T06
Q6 = (a*a + b*b + c*c)/(a*b + b*c + c*a)
chkv("T06 upper", (2*R*R + r*r)/(R + r)**2 - Q6); chkv("T06 lower", Q6 - (6*R - 3*r)/(5*R - r)); chkv("T06 lower>=1", (6*R-3*r)/(5*R-r) - 1)
ident("T06 upper end", 2*(Us - rs**2 - 4*Rs*rs)/(Us + rs**2 + 4*Rs*rs) - (2*Rs**2 + rs**2)/(Rs + rs)**2)
ident("T06 lower end", 2*(Gs - rs**2 - 4*Rs*rs)/(Gs + rs**2 + 4*Rs*rs) - (6*Rs - 3*rs)/(5*Rs - rs))
# ---- T07
Q7 = (d['ra'] + d['rb'] + d['rc'])/H
chkv("T07 ratio >= R(4R+r)/(2(R+r)^2)", Q7 - R*(4*R + r)/(2*(R + r)**2)); chkv("T07 >= 1", R*(4*R + r)/(2*(R + r)**2) - 1)
ident("T07 factor", (4*Rs**2 + Rs*rs) - (2*Rs**2 + 4*Rs*rs + 2*rs**2) - (2*Rs + rs)*(Rs - 2*rs))
# ---- T08 sum a^2b^2
S8 = a*a*b*b + b*b*c*c + c*c*a*a
F = u**2 - 2*(4*Rs*rs - rs**2)*u + (rs**2 + 4*Rs*rs)**2
ident("T08 F(u) form", (u + rs**2 + 4*Rs*rs)**2 - 16*Rs*rs*u - F)
chkv("T08 F identity", 1e-9 - np.abs(S8 - ((s*s + r*r + 4*R*r)**2 - 16*R*r*s*s))/S8)
ident("T08 F at Gerretsen", F.subs(u, Gs) - 16*rs**2*(9*Rs**2 - 5*Rs*rs + rs**2))
ident("T08 vertex gap", Gs - (4*Rs*rs - rs**2) - 4*rs*(3*Rs - rs))
chkv("T08 sum a^2b^2 bound", S8 - 16*r*r*(9*R*R - 5*R*r + r*r)); close("T08 equilateral value 432 r^4", S8[-3]/r[-3]**4, 432)
# ---- T09 altitudes
S9 = d['ha']**2 + d['hb']**2 + d['hc']**2
chkv("T09 bound", S9 - (36*r*r - 20*r**3/R + 4*r**4/R**2)); chkv("T09 >=27r^2", 36*r*r - 20*r**3/R + 4*r**4/R**2 - 27*r*r)
ident("T09 factor", 9*t**2 - 20*t + 4 - (9*t - 2)*(t - 2))
# ---- T10 sum a^4
S10 = a**4 + b**4 + c**4
F2 = 2*u**2 - 4*(4*Rs*rs + 3*rs**2)*u + 2*(rs**2 + 4*Rs*rs)**2
ident("T10 form", (2*(u - rs**2 - 4*Rs*rs))**2 - 2*F - F2)
ident("T10 value at upper end", F2.subs(u, Us) - 16*(2*Rs**4 - 2*Rs*rs**3 - rs**4))
chkv("T10 sum a^4 bound", 32*R**4 - 32*R*r**3 - 16*r**4 - S10)
Aa = 1e-4; close("T10 needle ratio -> 32", ((2*math.sin(Aa))**4 + 2*(2*math.cos(Aa/2))**4), 32, tol=1e-6)
true("T10 27R^4 false (small apex)", (2*math.sin(0.3))**4 + 2*(2*math.cos(0.15))**4 > 27)
# ---- T11 Kooi
K = R*(4*R + r)**2/(2*(2*R - r))
chkv("T11 s^2 <= R(4R+r)^2/(2(2R-r))", K - s*s)
Ks = Rs*(4*Rs + rs)**2/(2*(2*Rs - rs))
ident("T11 Gerretsen minus target", Us - Ks - 3*rs**2*(Rs - 2*rs)/(2*(2*Rs - rs)))
ident("T11 target minus Blundon rational part", Ks - (2*Rs**2 + 10*Rs*rs - rs**2) - (Rs - 2*rs)*(8*Rs**2 - 12*Rs*rs + rs**2)/(2*(2*Rs - rs)))
ident("T11 squared residue", (8*Rs**2 - 12*Rs*rs + rs**2)**2 - 16*(2*Rs - rs)**2*Rs*(Rs - 2*rs) - rs**2*(4*Rs + rs)**2)
tt = np.linspace(2, 200, 20001); Bu = 2*tt**2 + 10*tt - 1 + 2*(tt - 2)*np.sqrt(tt*(tt - 2))
chkv("T11 Blundon upper <= target (t grid)", tt*(4*tt + 1)**2/(2*(2*tt - 1)) - Bu)
true("T11 Gerretsen strictly weaker for t>2", np.all((4*tt[1:]**2 + 4*tt[1:] + 3) > tt[1:]*(4*tt[1:] + 1)**2/(2*(2*tt[1:] - 1))))
# ---- T12 sharpened lower
with np.errstate(all='ignore'):
    extra = np.where(R - 2*r > 1e-12*R, r*r*(R - 2*r)/(R - r), 0.0)
chkv("T12 sharpened lower bound", s*s - (G + extra))
Bl = 2*tt**2 + 10*tt - 1 - 2*(tt - 2)*np.sqrt(tt*(tt - 2))
chkv("T12 Blundon lower >= sharpened (t grid)", Bl - (16*tt - 5 + (tt - 2)/(tt - 1 + 1e-300)))
ident("T12 rationalisation", ((Rs - rs)**2 - Rs*(Rs - 2*rs)) - rs**2)
# ---- T13 isosceles family
sk = k + 2; ak = 2; bk = k + 1; r2 = k/(k + 2); Rr = ak*bk*bk/(4*sk)
ident("T13 R/r", Rr/r2 - (k + 1)**2/(2*k)); ident("T13 s^2/r^2", sk**2/r2 - (k + 2)**3/k)
ident("T13 s^2-16Rr+5r^2", sk**2 - 16*Rr + 5*r2 - (k - 1)**2*r2)
tk = (k + 1)**2/(2*k); ident("T13 t-2", tk - 2 - (k - 1)**2/(2*k))
for tv in [2.5, 3.0, 7.0, 40.0]:
    for sg in (-1, 1):
        kv = tv - 1 + sg*math.sqrt(tv*(tv - 2))
        val = (kv + 2)**3/kv; Bv = 2*tv*tv + 10*tv - 1 + sg*2*(tv - 2)*math.sqrt(tv*(tv - 2))
        close(f"T13 isosceles k={kv:.4f} realises Blundon (t={tv})", val, Bv)
        close(f"T13 t recovered t={tv} sg={sg}", (kv + 1)**2/(2*kv), tv)
true("T13 k<1 gives smaller s^2", (lambda kv: (kv+2)**3/kv < (1/kv+2)**3*kv)(3 - 1 - math.sqrt(3)))
# numerical: isosceles a=2,b=c=k+1
kk = np.exp(rng.uniform(-6, 6, 20000)); di = tdata(np.column_stack([2 + 0*kk, kk + 1, kk + 1]))
close("T13 numeric (k-1)^2 identity", np.abs((di['s']**2 - 16*di['R']*di['r'] + 5*di['r']**2)/di['r']**2 - (kk - 1)**2).max() / max(1, ((kk-1)**2).max()) , 0)
# ---- T14
S14 = d['x']**2 + d['y']**2 + d['z']**2
chkv("T14 <= (2R-r)^2", (2*R - r)**2 - S14); chkv("T14 >= 8Rr-7r^2", S14 - (8*R*r - 7*r*r))
ident("T14 end", Us - 2*rs**2 - 8*Rs*rs - (2*Rs - rs)**2)
# ---- T15
kc = 3*math.sqrt(3) - 4
chkv("T15 s <= 2R+(3sqrt3-4)r", 2*R + kc*r - s)
kq = 3*sp.sqrt(3) - 4
ident("T15 factor", (2*Rs + kq*rs)**2 - Us - (12*sp.sqrt(3) - 20)*rs*(Rs - 2*rs)); true("T15 12sqrt3>20", 12*math.sqrt(3) > 20)
close("T15 equilateral forces k", (3*math.sqrt(3) - 4), kc)
true("T15 smaller k fails at equilateral", 2*2 + (kc - 1e-3) < 3*math.sqrt(3))
# ---- T16
cA, cB, cC = (b*b+c*c-a*a)/(2*b*c), (c*c+a*a-b*b)/(2*c*a), (a*a+b*b-c*c)/(2*a*b)
S16 = cA*cB + cB*cC + cC*cA
chkv("T16 identity", 1e-7 - np.abs(S16 - (s*s + r*r - 4*R*R)/(4*R*R)))
chkv("T16 <= r(R+r)/R^2", r*(R + r)/R**2 - S16); chkv("T16 <= 3/4", 0.75 - r*(R + r)/R**2)
ident("T16 identity symbolic", ((1 + rs/Rs)**2 - (1 - 2*(ss**2 - (2*Rs + rs)**2)/(4*Rs**2)))/2 - (ss**2 + rs**2 - 4*Rs**2)/(4*Rs**2))
ident("T16 factor", 3*Rs**2 - 4*Rs*rs - 4*rs**2 - (3*Rs + 2*rs)*(Rs - 2*rs))
# ---- T17
S17 = d['ra']**3 + d['rb']**3 + d['rc']**3
chkv("T17 identity", 1e-7 - np.abs(S17 - ((4*R + r)**3 - 12*R*s*s))/S17)
chkv("T17 bound", S17 - (16*R**3 - 24*R*r*r + r**3)); chkv("T17 >= 81 r^3", 16*R**3 - 24*R*r*r + r**3 - 81*r**3)
ident("T17 end", (4*Rs + rs)**3 - 12*Rs*Us - (16*Rs**3 - 24*Rs*rs**2 + rs**3))
ident("T17 factor", 16*t**3 - 24*t - 80 - 8*(t - 2)*(2*t**2 + 4*t + 5))
# ---- T18
P18 = (d['ra'] + d['rb'])*(d['rb'] + d['rc'])*(d['rc'] + d['ra'])
chkv("T18 identity 4Rs^2", 1e-7 - np.abs(P18 - 4*R*s*s)/P18); chkv("T18 <= 27R^3", 27*R**3 - P18)
# ---- T19 decoy
ident("T19 Gerretsen residue", Gs - (2*Rs**2 + 8*Rs*rs + 3*rs**2) + 2*(Rs - 2*rs)**2)
aa, bb, cc = 3, 2, 2; sh = sp.Rational(7, 2); Dh = sp.sqrt(sh*(sh - aa)*(sh - bb)*(sh - cc)); rh = Dh/sh; Rh = sp.Integer(aa*bb*cc)/(4*Dh)
close("T19 (2,2,3) residue -1/7", float(sp.simplify(sh**2 - (2*Rh**2 + 8*Rh*rh + 3*rh**2))), -1/7)
ident("T19 r for (2,2,3)", rh - 3*sp.sqrt(7)/14); ident("T19 R for (2,2,3)", Rh - 4/sp.sqrt(7))
# right triangles: s = 2R + r and the inequality
m, n = rng.uniform(0.01, 10, (2, 100000)); hyp = np.hypot(m, n); dr = tdata(np.column_stack([m, n, hyp]))
chkv("T19 right: s=2R+r", 1e-9 - np.abs(dr['s'] - 2*dr['R'] - dr['r'])/dr['s'])
chkv("T19 right triangles hold", dr['s']**2 - (2*dr['R']**2 + 8*dr['R']*dr['r'] + 3*dr['r']**2))
ident("T19 right residue", (2*Rs + rs)**2 - (2*Rs**2 + 8*Rs*rs + 3*rs**2) - 2*((Rs - rs)**2 - 2*rs**2))
ac = (d['A'] < math.pi/2) & (d['B'] < math.pi/2) & (d['C'] < math.pi/2)
chkv("T19 numerical evidence (not proved in text): acute triangles hold", (s*s - (2*R*R + 8*R*r + 3*r*r))[ac])

# ================= Olympiad problems (c3rrs-o*) =================
A_, B_, C_ = d['A'], d['B'], d['C']; D_ = d['D']
acute = (A_ < math.pi/2) & (B_ < math.pi/2) & (C_ < math.pi/2)
nd = (r/R > 1e-3)
# O1 NMC 2004: sum 1/(ab) = 1/(2Rr) >= 1/R^2
S1 = 1/(a*b) + 1/(b*c) + 1/(c*a)
chkv("O1 NMC2004 identity sum 1/ab = 1/(2Rr)", (1e-7 - np.abs(S1*2*R*r - 1))[nd])
chkv("O1 NMC2004 sum 1/ab >= 1/R^2", (S1*R*R - 1)[nd])
# O2 Balkan 1996: OG^2 <= R^2 - 2Rr
OG2 = R*R - (a*a + b*b + c*c)/9
chkv("O2 Balkan1996 OG^2 <= R(R-2r)", (R*R - 2*R*r - OG2)/(R*R))
ident("O2 sum a^2 via Gerretsen", 2*(Gs - rs**2 - 4*Rs*rs) - 18*Rs*rs - 6*rs*(Rs - 2*rs))
# O3 Turkey 2000: t_a^2 = power of A wrt nine-point circle = R cos A * h_a ; sum <= 3R/2 (acute)
# coordinates: nine-point centre N = (A+B+C)/2 with O at origin; radius R/2
th = rng.uniform(0, 2*math.pi, (40000, 3)); Pt = np.stack([np.cos(th), np.sin(th)], -1)  # unit circumcircle, R=1
Av, Bv, Cv = Pt[:, 0], Pt[:, 1], Pt[:, 2]
def _n(V): return np.linalg.norm(V, axis=-1)
la, lb, lc = _n(Bv - Cv), _n(Cv - Av), _n(Av - Bv)
cA = (lb**2 + lc**2 - la**2)/(2*lb*lc); cB = (lc**2 + la**2 - lb**2)/(2*lc*la); cC = (la**2 + lb**2 - lc**2)/(2*la*lb)
ac3 = (cA > 1e-3) & (cB > 1e-3) & (cC > 1e-3)
Nc = (Av + Bv + Cv)/2
Dar = 0.5*np.abs((Bv - Av)[:, 0]*(Cv - Av)[:, 1] - (Bv - Av)[:, 1]*(Cv - Av)[:, 0])
def tsq(V): return (_n(V - Nc))**2 - 0.25
T3 = tsq(Av)/(2*Dar/la) + tsq(Bv)/(2*Dar/lb) + tsq(Cv)/(2*Dar/lc)
chkv("O3 Turkey2000 t_a^2/h_a = R cos A", (1e-7 - np.abs(tsq(Av)/(2*Dar/la) - cA))[ac3])
chkv("O3 Turkey2000 sum <= 3R/2", (1.5 - T3)[ac3])
chkv("O3 sum cos = 1 + r/R", 1e-9 - np.abs(np.cos(A_) + np.cos(B_) + np.cos(C_) - 1 - r/R))
# O4 India TST 2003
ra_, rb_, rc_ = d['ra'], d['rb'], d['rc']
chkv("O4 r_a = s tan(A/2)", (1e-5 - np.abs(ra_/(s*np.tan(A_/2)) - 1))[nd])
hyp = (a > ra_) & (b > rb_) & (c > rc_)
true("O4 hypothesis => acute", acute[hyp].all(), f"{hyp.sum()} samples")
chkv("O4 r + sum r_a = 4R + 2r", 1e-9 - np.abs(r + ra_ + rb_ + rc_ - 4*R - 2*r)/R)
chkv("O4 conclusion on hypothesis", (2*s - (r + ra_ + rb_ + rc_))[hyp])
chkv("O4 acute <=> s > 2R + r (prod cos identity)", 1e-7 - np.abs(np.cos(A_)*np.cos(B_)*np.cos(C_) - (s*s - (2*R + r)**2)/(4*R*R)))
# O5 Canada 2005: max KP/R^3 = 27/4
K5 = D_*2*s/R**3
chkv("O5 Canada2005 KP/R^3 <= 27/4", 27/4 - K5)
close("O5 equilateral value", K5[-3], 27/4)
tt = sp.symbols('tt', positive=True)
ident("O5 factor", 27 - 8*tt*(4 + 4*tt + 3*tt**2) - (1 - 2*tt)*(12*tt**2 + 22*tt + 27))
# O6 JBMO SL 2018 G4
P1, P2, P3 = c*r/2, a*r/2, b*r/2
S6 = R**4/P1**2 + R**4/P2**2 + R**4/P3**2
chkv("O6 JBMO SL2018 >= 16", (S6 - 16)/S6)
chkv("O6 sum 1/c^2 >= sum 1/ab", (1/a**2 + 1/b**2 + 1/c**2 - S1)/S1)
# O7 Korea 2007: l_a = w_a sin A, product/l^3 <= 1/64
wa = 2*b*c*np.cos(A_/2)/(b + c); wb = 2*c*a*np.cos(B_/2)/(c + a); wc = 2*a*b*np.cos(C_/2)/(a + b)
L7 = wa*np.sin(A_)*wb*np.sin(B_)*wc*np.sin(C_)/(2*s)**3
chkv("O7 Korea2007 <= 1/64", 1/64 - L7)
chkv("O7 w_a^2 <= s(s-a)", s*(s - a) - wa**2)
chkv("O7 bound r^2/(16R^2)", r*r/(16*R*R) - L7)
# explicit coordinates for l_a: D on BC, projections on AB, AC
Ax0 = np.zeros_like(a); Bx = np.column_stack([c, 0*c]); Cx = np.column_stack([b*np.cos(A_), b*np.sin(A_)]); Ax = np.column_stack([Ax0, Ax0])
Dp = (b[:, None]*Bx + c[:, None]*Cx)/(b + c)[:, None]
def _foot(P, U, W):
    dd = W - U; tq = ((P - U)*dd).sum(1)/(dd*dd).sum(1); return U + tq[:, None]*dd
la7 = _n(_foot(Dp, Ax, Bx) - _foot(Dp, Ax, Cx))
chkv("O7 l_a = w_a sin A (coordinates)", 1e-6 - np.abs(la7 - wa*np.sin(A_))/(wa + 1e-300))
# O8 Iran 1991: sum IA'/IA = 2R/r - 1 >= 3 ; sum IA' >= sum IA
IA = r/np.sin(A_/2); IB = r/np.sin(B_/2); IC = r/np.sin(C_/2)
IA2, IB2, IC2 = 2*R*np.sin(A_/2), 2*R*np.sin(B_/2), 2*R*np.sin(C_/2)
chkv("O8 IA.IA' = 2Rr", 1e-7 - np.abs(IA*IA2/(2*R*r) - 1))
S8 = IA2/IA + IB2/IB + IC2/IC
chkv("O8 identity 2R/r - 1", 1e-6 - np.abs(S8 - (2*R/r - 1))/S8)
chkv("O8 part 1 >= 3", S8 - 3)
chkv("O8 part 2 sum IA' >= sum IA", (IA2 + IB2 + IC2 - IA - IB - IC)/(IA2 + IB2 + IC2))
chkv("O8 IA/IA' = (b+c-a)/a", (1e-5 - np.abs(IA/IA2 - (b + c - a)/a))[nd])
chkv("O8 IA' = a/(2cos(A/2))", (1e-5 - np.abs(IA2 - a/(2*np.cos(A_/2)))/IA2)[nd])
# O9 ISL 1993: R=1, orthic inradius p <= 1 - (1+r)^2/3
cosA, cosB, cosC = np.cos(A_), np.cos(B_), np.cos(C_)
# orthic inradius computed directly from coordinates (feet of the altitudes)
Fd, Fe, Ff = _foot(Ax, Bx, Cx), _foot(Bx, Cx, Ax), _foot(Cx, Ax, Bx)
e1, e2, e3 = _n(Fe - Ff), _n(Ff - Fd), _n(Fd - Fe); sg = (e1 + e2 + e3)/2
pin = np.sqrt(np.clip(sg*(sg - e1)*(sg - e2)*(sg - e3), 0, None))/sg
good = (np.abs(cosA*cosB*cosC) > 1e-6) & nd
chkv("O9 acute p = 2R prod cos", (1e-6*R - np.abs(pin - 2*R*cosA*cosB*cosC))[good & acute])
obA = good & (cosA < 0)
chkv("O9 obtuse at A: p = -2R cosA sinB sinC", (1e-6*R - np.abs(pin + 2*R*cosA*np.sin(B_)*np.sin(C_)))[obA])
chkv("O9 ISL1993 p/R <= 1 - (1+r/R)^2/3", (1 - (1 + r/R)**2/3 - pin/R)[good])
chkv("O9 acute: p <= r^2/R", (r*r/R - pin)[good & acute])
chkv("O9 non-acute: r/R <= sqrt2 - 1", (math.sqrt(2) - 1 - r/R)[~acute])
chkv("O9 non-acute: p/R <= 1/4 < 1/3", (0.25 - pin/R)[good & ~acute])
chkv("O9 1+r/R <= cosA + 2 sin(A/2) for A >= 90", (np.cos(A_) + 2*np.sin(A_/2) - 1 - r/R)[cosA <= 0])
ident("O9 Gerretsen end", (Us - (2*Rs + rs)**2) - 2*rs**2)
ident("O9 final factor", rs**2 - (1 - (1 + rs)**2/3) - sp.Rational(2, 3)*(2*rs - 1)*(rs + 1))
uu = sp.symbols('uu')
ident("O9 1+r/R <= 1 + 2u - 2u^2 at u=1/sqrt2 gives sqrt2", (1 + 2*uu - 2*uu**2).subs(uu, 1/sp.sqrt(2)) - sp.sqrt(2))
finish()
