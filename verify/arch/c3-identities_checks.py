import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section 3 (identities): c3identities-01 .. 21

def tri(T):
    """Elements of the triangles with sides T (rows a,b,c), computed from coordinates where geometry is claimed."""
    a, b, c = T.T
    s = (a + b + c) / 2; x, y, z = s - a, s - b, s - c
    D = np.sqrt(s * x * y * z); R = a * b * c / (4 * D); r = D / s
    A = np.arccos(np.clip((b*b + c*c - a*a) / (2*b*c), -1, 1))
    B = np.arccos(np.clip((c*c + a*a - b*b) / (2*c*a), -1, 1))
    C = np.pi - A - B
    # coordinates: B=(0,0), C=(a,0), A=(u,v)
    u = (a*a + c*c - b*b) / (2*a); v = np.sqrt(np.maximum(c*c - u*u, 0))
    P = dict(A=np.stack([u, v], 1), B=np.stack([0*a, 0*a], 1), C=np.stack([a, 0*a], 1))
    O = np.stack([a/2, (u*u + v*v - a*u) / (2*v)], 1)
    H = P['A'] + P['B'] + P['C'] - 2*O
    I = (a[:, None]*P['A'] + b[:, None]*P['B'] + c[:, None]*P['C']) / (2*s)[:, None]
    return dict(a=a, b=b, c=c, s=s, x=x, y=y, z=z, D=D, R=R, r=r, A=A, B=B, C=C, P=P, O=O, H=H, I=I)

def dist(P, Q): return np.sqrt(((P - Q)**2).sum(1))

T = triangles()
# extra obtuse and near-degenerate samples
k = 40000
ob = np.column_stack([np.ones(k)*1.0, rng.uniform(0.01, 0.7, k), rng.uniform(0.01, 0.7, k)])
ob = ob[(ob[:, 1] + ob[:, 2] > 1.0001)]
T = np.vstack([T, ob])
E = tri(T)
a, b, c, s, x, y, z, D, R, r = (E[q] for q in "a b c s x y z D R r".split())
A, B, C = E['A'], E['B'], E['C']
ra, rb, rc = D/x, D/y, D/z
ha, hb, hc = 2*D/a, 2*D/b, 2*D/c
true("samples include obtuse triangles", (np.maximum(np.maximum(A, B), C) > np.pi/2).sum() > 10000)
true("samples include near-degenerate ones", (r/R < 1e-3).sum() > 100)

def rel(u, w): return np.abs(u - w) / np.maximum(1, np.abs(w))

# symbolic dictionary
X, Y, Z = sp.symbols('x y z', positive=True)
S_ = X + Y + Z; Dl = sp.sqrt(S_*X*Y*Z); a_, b_, c_ = Y+Z, Z+X, X+Y
R_ = a_*b_*c_/(4*Dl); r_ = Dl/S_
ident("Rrs: xy+yz+zx = r^2+4Rr", X*Y+Y*Z+Z*X - (r_**2 + 4*R_*r_))
ident("Rrs: xyz = r^2 s", X*Y*Z - r_**2*S_)
ident("Rrs: ab+bc+ca = s^2+r^2+4Rr", a_*b_+b_*c_+c_*a_ - (S_**2 + r_**2 + 4*R_*r_))

# 01 testbed
ident("T01 sum a/(s-a) = (4R-2r)/r", a_/X + b_/Y + c_/Z - (4*R_ - 2*r_)/r_)
chk("T01 sum a/(s-a) >= 6", lambda a,b,c: (a/((b+c-a)/2) + b/((c+a-b)/2) + c/((a+b-c)/2)) - 6, T)
close("T01 equilateral value 6", 3*1/(0.5), 6)
ident("T01 var: sum a^2/(s-a) = 4s(R-r)/r", a_**2/X + b_**2/Y + c_**2/Z - 4*S_*(R_ - r_)/r_)
ident("T01 var: sum (s-a)/a = (s^2+r^2-8Rr)/(4Rr)", X/a_ + Y/b_ + Z/c_ - (S_**2 + r_**2 - 8*R_*r_)/(4*R_*r_))
# 02
true("T02 sum h_a", rel(ha+hb+hc, (s*s + r*r + 4*R*r)/(2*R)).max() < 1e-8)
true("T02 sum h_a h_b", rel(ha*hb+hb*hc+hc*ha, 2*r*s*s/R).max() < 1e-8)
true("T02 prod h_a", rel(ha*hb*hc, 2*r*r*s*s/R).max() < 1e-8)
true("T02 sum 1/h_a = 1/r", rel(1/ha+1/hb+1/hc, 1/r).max() < 1e-8)
# 03
ra_, rb_, rc_ = Dl/X, Dl/Y, Dl/Z
ident("T03 sum r_a = 4R+r", ra_+rb_+rc_ - (4*R_ + r_))
ident("T03 sum r_a r_b = s^2", ra_*rb_+rb_*rc_+rc_*ra_ - S_**2)
ident("T03 prod r_a = r s^2", ra_*rb_*rc_ - r_*S_**2)
true("T03 cubic vanishes at r_a", (np.abs(ra**3 - (4*R+r)*ra**2 + s*s*ra - r*s*s) / np.maximum(1, ra**3)).max() < 1e-6)
chk("T03 sum r_a^2 >= 27 r^2", lambda a,b,c: (lambda e: ((e['D']/e['x'])**2+(e['D']/e['y'])**2+(e['D']/e['z'])**2 - 27*e['r']**2))(tri(np.column_stack([a,b,c]))), T)
# 04
ident("T04 (a+b)(b+c)(c+a) = 2s(s^2+r^2+2Rr)", (a_+b_)*(b_+c_)*(c_+a_) - 2*S_*(S_**2 + r_**2 + 2*R_*r_))
true("T04 product of sums of sines", rel((np.sin(A)+np.sin(B))*(np.sin(B)+np.sin(C))*(np.sin(C)+np.sin(A)), s*(s*s+r*r+2*R*r)/(4*R**3)).max() < 1e-7)
chk("T04 product <= 3 sqrt3", lambda A,B,C: 3*np.sqrt(3) - (np.sin(A)+np.sin(B))*(np.sin(B)+np.sin(C))*(np.sin(C)+np.sin(A)), triangle_angles())
# 05 discriminant and Blundon
Rs, rs, ss = sp.symbols('R r s', positive=True)
e1, e2, e3 = ss, rs*(4*Rs + rs), rs**2*ss
disc = e1**2*e2**2 - 4*e2**3 - 4*e1**3*e3 + 18*e1*e2*e3 - 27*e3**2
ident("T05 discriminant formula", disc - 4*rs**2*(-ss**4 + 2*(2*Rs**2 + 10*Rs*rs - rs**2)*ss**2 - rs*(4*Rs + rs)**3))
ident("T05 discriminant of cubic = prod (x-y)^2", sp.expand(((X-Y)*(Y-Z)*(Z-X))**2 - (S_**2*(X*Y+Y*Z+Z*X)**2 - 4*(X*Y+Y*Z+Z*X)**3 - 4*S_**3*X*Y*Z + 18*S_*(X*Y+Y*Z+Z*X)*X*Y*Z - 27*(X*Y*Z)**2)))
ident("T05 a-b = y-x", a_ - b_ - (Y - X))
ident("T05 coefficient of s^2", (4*Rs+rs)**2 + 18*rs*(4*Rs+rs) - 27*rs**2 - (16*Rs**2 + 80*Rs*rs - 8*rs**2))
ident("T05 P^2 - r(4R+r)^3 = 4R(R-2r)^3", (2*Rs**2 + 10*Rs*rs - rs**2)**2 - rs*(4*Rs + rs)**3 - 4*Rs*(Rs - 2*rs)**3)
true("T05 numeric discriminant identity", (np.abs(((a-b)*(b-c)*(c-a))**2 - 4*r*r*(-s**4 + 2*(2*R*R+10*R*r-r*r)*s*s - r*(4*R+r)**3)) / s**6).max() < 1e-9)
P_ = 2*R*R + 10*R*r - r*r; q_ = 2*(R - 2*r)*np.sqrt(np.maximum(R*(R - 2*r), 0))
true("T05 Blundon both sides on samples", ((s*s - (P_ - q_)) / (R*R) > -1e-7).all() and (((P_ + q_) - s*s) / (R*R) > -1e-7).all())
# 06 testbed
true("T06 sum cosA/a = sum a^2/(8 R Delta)", rel(np.cos(A)/a + np.cos(B)/b + np.cos(C)/c, (a*a+b*b+c*c)/(8*R*D)).max() < 1e-7)
true("T06 inequality on all samples", ((np.cos(A)/a + np.cos(B)/b + np.cos(C)/c - np.sqrt(3)/(2*R)) * R > -1e-9).all())
close("T06 equilateral", 3*0.5/np.sqrt(3), np.sqrt(3)/2)
true("T06 var sum sinA/a = 3/(2R)", rel(np.sin(A)/a + np.sin(B)/b + np.sin(C)/c, 3/(2*R)).max() < 1e-8)
true("T06 var sum a cos A = 2Delta/R", rel(a*np.cos(A) + b*np.cos(B) + c*np.cos(C), 2*D/R).max() < 1e-6)
# 07
chk("T07 sum a/(b+c) >= 3/2", lambda a,b,c: a/(b+c)+b/(c+a)+c/(a+b) - 1.5, T)
chk("T07 sum a/(b+c) < 2", lambda a,b,c: 2 - (a/(b+c)+b/(c+a)+c/(a+b)), T)
true("T07 sine form equals side form", rel(np.sin(A)/(np.sin(B)+np.sin(C)), a/(b+c)).max() < 1e-7)
# 08
true("T08 sum 1/(sinA sinB) = 2R/r", rel(1/(np.sin(A)*np.sin(B)) + 1/(np.sin(B)*np.sin(C)) + 1/(np.sin(C)*np.sin(A)), 2*R/r).max() < 1e-6)
true("T08 prod sin = rs/(2R^2)", rel(np.sin(A)*np.sin(B)*np.sin(C), r*s/(2*R*R)).max() < 1e-6)
true("T08 2R/r >= 4 on all samples", (2*R/r - 4 > -1e-9).all())
# 10 testbed
AI = dist(E['P']['A'], E['I']); BI = dist(E['P']['B'], E['I']); CI = dist(E['P']['C'], E['I'])
m = r/R > 1e-4
true("T10 AI^2 = bc x / s (coordinates)", rel(AI**2, b*c*x/s)[m].max() < 1e-6)
true("T10 AI^2 = x^2 + r^2", rel(AI**2, x*x + r*r)[m].max() < 1e-6)
true("T10 sum AI^2/(bc) = 1", rel(AI**2/(b*c) + BI**2/(c*a) + CI**2/(a*b), 1)[m].max() < 1e-6)
true("T10 AI BI CI <= abc/(3 sqrt3)", ((a*b*c/(3*np.sqrt(3)) - AI*BI*CI) / (a*b*c) > -1e-9)[m].all())
true("T10 var AI+BI+CI <= sqrt(ab+bc+ca)", ((np.sqrt(a*b+b*c+c*a) - AI - BI - CI) / (a+b+c) > -1e-9)[m].all())
true("T10 AI BI CI = 4 R r^2", rel(AI*BI*CI, 4*R*r*r)[m].max() < 1e-6)
# 11
true("T11 sum cot(A/2) = s/r", rel(1/np.tan(A/2) + 1/np.tan(B/2) + 1/np.tan(C/2), s/r).max() < 1e-6)
true("T11 prod cot(A/2) = s/r", rel(1/(np.tan(A/2)*np.tan(B/2)*np.tan(C/2)), s/r).max() < 1e-6)
chk("T11 sum cot(A/2) >= 3 sqrt3", lambda A,B,C: 1/np.tan(A/2)+1/np.tan(B/2)+1/np.tan(C/2) - 3*np.sqrt(3), triangle_angles())
# 12
ident("T12 bc/(yz) expansion", (X+Y)*(X+Z)/(Y*Z) - (X**2/(Y*Z) + X/Y + X/Z + 1))
chk("T12 sum 1/sin^2(A/2) >= 12", lambda A,B,C: 1/np.sin(A/2)**2+1/np.sin(B/2)**2+1/np.sin(C/2)**2 - 12, triangle_angles())
true("T12 sin^2(A/2) = yz/(bc)", rel(np.sin(A/2)**2, y*z/(b*c)).max() < 1e-6)
# 13 contact triangle (coordinates)
def touch(Pv, Qv, t):   # point on segment PQ at distance t from P
    d = Qv - Pv; return Pv + d * (t / np.sqrt((d**2).sum(1)))[:, None]
Pa, Pb, Pc = E['P']['A'], E['P']['B'], E['P']['C']
Dp = touch(Pb, Pc, y); Ep = touch(Pa, Pc, x); Fp = touch(Pa, Pb, x)
true("T13 contact points at distance r from I", (np.abs(dist(Dp, E['I']) - r) / np.maximum(r, 1e-300))[m].max() < 1e-5)
SEF = dist(Ep, Fp)**2 + dist(Fp, Dp)**2 + dist(Dp, Ep)**2
true("T13 sum EF^2 = 2r^2(4R+r)/R", (np.abs(SEF - 2*r*r*(4*R+r)/R) / (r*r))[m].max() < 1e-5)
true("T13 EF = 2r cos(A/2)", (np.abs(dist(Ep, Fp) - 2*r*np.cos(A/2)) / r)[m].max() < 1e-5)
ident("T13 tangent-length form", 4*X*Y*Z*(X/((X+Y)*(X+Z)) + Y/((Y+Z)*(Y+X)) + Z/((Z+X)*(Z+Y))) - 8*X*Y*Z*(X*Y+Y*Z+Z*X)/(a_*b_*c_))
true("T13 8r^2 < sum <= 9r^2", ((SEF/(r*r) > 8 - 1e-9) & (SEF/(r*r) < 9 + 1e-6))[m].all())
# 14 testbed: Carnot
Ov = E['O']
def dline(Pt, U, V):
    d = V - U; w = Pt - U
    return np.abs(d[:, 0]*w[:, 1] - d[:, 1]*w[:, 0]) / np.sqrt((d**2).sum(1))
da, db, dc = dline(Ov, Pb, Pc), dline(Ov, Pc, Pa), dline(Ov, Pa, Pb)
ac = (np.maximum(np.maximum(A, B), C) < np.pi/2) & m
obA = (A > np.pi/2 + 1e-6) & m
true("T14 acute: d_a+d_b+d_c = R+r", rel(da+db+dc, R+r)[ac].max() < 1e-6)
true("T14 acute: d_a = R cos A", rel(da, R*np.cos(A))[ac].max() < 1e-6)
true("T14 acute: 3r <= sum <= 3R/2", (((da+db+dc) - 3*r > -1e-9*R) & (1.5*R - (da+db+dc) > -1e-9*R))[ac].all())
true("T14 obtuse at A: d_b+d_c-d_a = R+r", rel(db+dc-da, R+r)[obA].max() < 1e-6)
true("T14 obtuse case present", obA.sum() > 1000)
close("T14 figure: 1+sqrt2+sqrt5 = R+r", 1+np.sqrt(2)+np.sqrt(5), np.sqrt(10) + 2*12/(6+np.sqrt(20)+np.sqrt(32)))
# 15
Hv = E['H']
AH, BH, CH = dist(Pa, Hv), dist(Pb, Hv), dist(Pc, Hv)
true("T15 acute: AH+BH+CH = 2(R+r)", rel(AH+BH+CH, 2*(R+r))[ac].max() < 1e-5)
true("T15 obtuse A: BH+CH-AH = 2(R+r)", rel(BH+CH-AH, 2*(R+r))[obA].max() < 1e-5)
true("T15 AH = 2R|cos A|", rel(AH, 2*R*np.abs(np.cos(A)))[m].max() < 1e-5)
# 16
true("T16 sum a cot A = 2(R+r) (all triangles)", rel(a/np.tan(A) + b/np.tan(B) + c/np.tan(C), 2*(R+r))[m].max() < 1e-6)
true("T16 2(R+r) <= 3R", (3*R - 2*(R+r) > -1e-9*R).all())
# 17
chk("T17 sum h_a/r_a >= 3", lambda a,b,c: 2*((b+c-a)/2/a + (c+a-b)/2/b + (a+b-c)/2/c) - 3, T)
true("T17 h_a/r_a = 2x/a", rel(ha/ra, 2*x/a).max() < 1e-8)
true("T17 sum r_a/h_a = (2R-r)/r", rel(ra/ha + rb/hb + rc/hc, (2*R - r)/r).max() < 1e-6)
true("T17 sum r_a/h_a >= 3", ((2*R - r)/r - 3 > -1e-9).all())
# 18
S18 = 1/AI**2 + 1/BI**2 + 1/CI**2
true("T18 sum 1/AI^2 = (2R-r)/(2Rr^2)", (np.abs(S18*r*r - (2*R - r)/(2*R)))[m].max() < 1e-6)
true("T18 3/(4r^2) <= sum < 1/r^2", ((S18*r*r - 0.75 > -1e-9) & (S18*r*r < 1))[m].all())
ident("T18 lower-bound gap", (2*Rs - rs)/(2*Rs*rs**2) - sp.Rational(3, 4)/rs**2 - (Rs - 2*rs)/(4*Rs*rs**2))
# 19
true("T19 prod cos(A/2) = s/(4R)", rel(np.cos(A/2)*np.cos(B/2)*np.cos(C/2), s/(4*R)).max() < 1e-7)
chk("T19 prod cos(A/2) <= 3sqrt3/8", lambda A,B,C: 3*np.sqrt(3)/8 - np.cos(A/2)*np.cos(B/2)*np.cos(C/2), triangle_angles())
# 20 decoy
Ad, Bd = np.radians(150), np.radians(15)
sum20 = 2*abs(np.cos(Ad)) + 4*np.cos(Bd)
true("T20 counterexample 150-15-15 exceeds 3R", sum20 > 3, f"{sum20:.4f}R")
close("T20 value sqrt3+sqrt6+sqrt2", sum20, np.sqrt(3)+np.sqrt(6)+np.sqrt(2))
true("T20 AH+BH+CH < 6R on all samples", ((AH+BH+CH)/R < 6)[m].all())
eps = 1e-4; close("T20 family tends to 6R", 2*(2*np.cos(eps) + abs(np.cos(np.pi - 2*eps))), 6, tol=1e-6)
true("T20 acute/right: sum <= 3R", ((AH+BH+CH)/R < 3 + 1e-7)[ac].all())
# 21
true("T21 prod (r_a - r) = 4Rr^2", rel((ra-r)*(rb-r)*(rc-r), 4*R*r*r).max() < 1e-6)
true("T21 prod (r_a + r_b) = 4Rs^2", rel((ra+rb)*(rb+rc)*(rc+ra), 4*R*s*s).max() < 1e-6)
ident("T21 r_a - r = r a/x", Dl/X - Dl/S_ - r_*a_/X)
chk("T21 ratio s^2/r^2 >= 27", lambda a,b,c: (lambda e: e['s']**2/e['r']**2 - 27)(tri(np.column_stack([a,b,c]))), T)

# ---- Olympiad problems o1..o10 ----
acute = (np.maximum(np.maximum(A, B), C) < np.pi/2)
true("O: samples include acute and obtuse", acute.sum() > 1000 and (~acute).sum() > 1000)
cotA, cotB, cotC = 1/np.tan(A), 1/np.tan(B), 1/np.tan(C)
# o1 Baltic Way 1997: 2b^2=a^2+c^2 => cot^2 B >= cot A cot C
th = rng.uniform(0, np.pi/2, 200000); a1 = np.cos(th)*np.sqrt(2); c1 = np.sin(th)*np.sqrt(2); b1 = np.ones_like(th)
ok = (a1 + c1 > b1) & (b1 + c1 > a1) & (a1 + b1 > c1)
E1 = tri(np.column_stack([a1, b1, c1])[ok])
true("O1 constraint 2b^2=a^2+c^2", np.allclose(2*E1['b']**2, E1['a']**2 + E1['c']**2))
true("O1 cot^2B >= cotA cotC", (1/np.tan(E1['B'])**2 - 1/np.tan(E1['A'])/np.tan(E1['C']) > -1e-9).all())
true("O1 cot A = (b^2+c^2-a^2)/(4 Delta)", rel(cotA, (b*b + c*c - a*a)/(4*D)).max() < 1e-6)
aa, bb, cc = sp.symbols('aa bb cc', positive=True)
ident("O1 algebra", (2*cc**2 - bb**2)*(2*aa**2 - bb**2) - (4*aa**2*cc**2 - 2*bb**2*(aa**2 + cc**2) + bb**4))
close("O1 equality (equilateral)", (1/math.tan(math.pi/3))**2 - (1/math.tan(math.pi/3))**2, 0)
# o2 Italy TST 1999: DE = a(s-a)/s <= s/4, via coordinates
k_ = x/s
def cr2(U, V): return U[:, 0]*V[:, 1] - U[:, 1]*V[:, 0]
Dp = E['P']['A'] + k_[:, None]*(E['P']['B'] - E['P']['A']); Ep = E['P']['A'] + k_[:, None]*(E['P']['C'] - E['P']['A'])
true("O2 DE is tangent to the incircle (distance from I = r)", (np.abs(np.abs(cr2(Ep - Dp, E['I'] - Dp))/dist(Dp, Ep) - r)/r)[r/R > 1e-3].max() < 1e-6)
true("O2 DE = a(s-a)/s", rel(dist(Dp, Ep), a*x/s).max() < 1e-8)
chk("O2 DE <= perimeter/8", lambda a,b,c: (a+b+c)/8 - a*(b+c-a)/(a+b+c), T)
close("O2 equality at b+c=3a (a=1, s=2)", 1*(2-1)/2, 2/4)
# o3 Sharygin 2008
true("O3 1/sqrt(2 sinA) = sqrt(bc)/(2 sqrt Delta)", rel(1/np.sqrt(2*np.sin(A)), np.sqrt(b*c)/(2*np.sqrt(D))).max() < 1e-6)
chk("O3 sum 1/sqrt(2 sin) <= sqrt(s/r)", lambda a,b,c: (lambda e: np.sqrt(e['s']/e['r']) - (1/np.sqrt(2*np.sin(e['A'])) + 1/np.sqrt(2*np.sin(e['B'])) + 1/np.sqrt(2*np.sin(e['C'])))) (tri(np.column_stack([a,b,c]))), T)
close("O3 equilateral equality", 3/math.sqrt(math.sqrt(3)), math.sqrt(3*math.sqrt(3)))
# o4 Iran 1997
true("O4 a/(b+c) = sin(A/2)/cos((B-C)/2)", rel(a/(b+c), np.sin(A/2)/np.cos((B-C)/2)).max() < 1e-6)
v4 = a*b*c/((a+b)*(b+c)*(c+a)) - np.sin(A/2)*np.sin(B/2)*np.sin(C/2)
true("O4 prod sin(A/2) <= abc/prod(a+b)", (v4 > -1e-12).all(), f"min={v4.min():.2e}")
ident("O4 Gerretsen remark: 8R^2-2Rr-r^2-(4R^2+4Rr+3r^2) = 2(2R+r)(R-2r)", 8*Rs**2 - 2*Rs*rs - rs**2 - (4*Rs**2 + 4*Rs*rs + 3*rs**2) - 2*(2*Rs + rs)*(Rs - 2*rs))
ident("O4 dictionary RHS", a_*b_*c_/((a_+b_)*(b_+c_)*(c_+a_)) - 2*R_*r_/(S_**2 + r_**2 + 2*R_*r_))
# o5 Morocco 2011
true("O5 1+cot^2 A = 4R^2/a^2", rel(1 + cotA**2, 4*R*R/(a*a)).max() < 1e-6)
v5 = cotA**2 + cotB**2 + cotC**2 - 3*(9*R*R/(s*s) - 1)
true("O5 inequality", (v5 / np.maximum(1, np.abs(v5)) > -1e-9).all(), f"min={v5.min():.2e}")
close("O5 equilateral equality", 3*(1/3) - 3*(9/(1.5*math.sqrt(3))**2 - 1), 0)
# o6 INMO 2004
true("O6 r_a + r_b = 4R cos^2(C/2)", rel(ra + rb, 4*R*np.cos(C/2)**2).max() < 1e-6)
true("O6 r_a - r_b = Delta(a-b)/(xy)", (np.abs(ra - rb - D*(a - b)/(x*y)) / np.maximum(1, ra)).max() < 1e-6)
m6 = 2*R <= ra
true("O6 2R<=r_a => a>b, a>c, 2R>r_b, 2R>r_c", m6.sum() > 1000 and ((a > b) & (a > c) & (2*R > rb) & (2*R > rc))[m6].all(), f"{m6.sum()} samples")
# o7 INMO 2009 (acute)
O_, H_ = E['O'], E['H']
AH, BH, CH = dist(E['P']['A'], H_), dist(E['P']['B'], H_), dist(E['P']['C'], H_)
hmax = np.maximum(np.maximum(ha, hb), hc)
true("O7 AH = 2 d_a = 2R cos A (acute)", rel(AH[acute], 2*R[acute]*np.cos(A[acute])).max() < 1e-6)
true("O7 AH+BH+CH <= 2 h_max (acute)", ((2*hmax - AH - BH - CH)/R)[acute & (r/R > 1e-3)].min() > -1e-7)
true("O7 sum a d_a = 2 Delta (acute)", rel((a*R*np.cos(A) + b*R*np.cos(B) + c*R*np.cos(C))[acute], 2*D[acute]).max() < 1e-6)
true("O7 can fail for obtuse (sanity of hypothesis)", ((2*hmax - AH - BH - CH) < 0)[~acute].any())
# o8 ISL 1990: GH^2 - IG^2 - IH^2 = (4/3) r (R-2r)
G_ = (E['P']['A'] + E['P']['B'] + E['P']['C'])/3; I_ = E['I']
IG2, IH2, GH2 = dist(I_, G_)**2, dist(I_, H_)**2, dist(G_, H_)**2
good = r/R > 1e-3
true("O8 identity GH^2-IG^2-IH^2 = 4r(R-2r)/3", (np.abs(GH2 - IG2 - IH2 - 4*r*(R - 2*r)/3)/R**2)[good].max() < 1e-7)
GH2s = sp.Rational(4, 9)*(9*Rs**2 - 2*(ss**2 - rs**2 - 4*Rs*rs)); IG2s = (ss**2 + 5*rs**2 - 16*Rs*rs)/9; IH2s = 4*Rs**2 + 4*Rs*rs + 3*rs**2 - ss**2
ident("O8 symbolic", GH2s - IG2s - IH2s - sp.Rational(4, 3)*rs*(Rs - 2*rs))
cosGIH = ((G_ - I_)*(H_ - I_)).sum(1) / (dist(G_, I_)*dist(H_, I_))
scal = (np.abs(a - b) + np.abs(b - c)) / s > 1e-3
true("O8 angle GIH > 90 for unequal sides", (cosGIH[good & scal] < 0).all())
# o9 Moldova TST 2006
L9 = a*np.sqrt(y*z/(b*c)) + b*np.sqrt(z*x/(c*a)) + c*np.sqrt(x*y/(a*b))
true("O9 sqrt((s-b)(s-c)/bc) = sin(A/2)", rel(np.sqrt(y*z/(b*c)), np.sin(A/2)).max() < 1e-6)
true("O9 sum >= s", ((L9 - s)/s > -1e-12).all(), f"min={((L9-s)/s).min():.2e}")
sg = X*Y + Y*Z + Z*X
Pp = 3*(X**3*Y + X*Y**3 + Y**3*Z + Y*Z**3 + Z**3*X + Z*X**3) - 4*(X**2*Y**2 + Y**2*Z**2 + Z**2*X**2) - 2*X*Y*Z*(X + Y + Z)
ident("O9 sum of HM bounds minus s", 2*Y*Z*(Y+Z)/(sg + Y*Z) + 2*Z*X*(Z+X)/(sg + Z*X) + 2*X*Y*(X+Y)/(sg + X*Y) - (X+Y+Z) - X*Y*Z*Pp/((sg+Y*Z)*(sg+Z*X)*(sg+X*Y)))
ident("O9 P as a sum of squares", Pp - (3*(X*Y*(X-Y)**2 + Y*Z*(Y-Z)**2 + Z*X*(Z-X)**2) + (X*Y-Y*Z)**2 + (Y*Z-Z*X)**2 + (Z*X-X*Y)**2))
ident("O9 HM form", 2/((X+Y)/Y + (X+Z)/Z) - 2*Y*Z/(sg + Y*Z))
Qv = rng.exponential(1, (200000, 3)); xq, yq, zq = Qv.T
true("O9 HM bound termwise", (np.sqrt(yq/(xq+yq)*zq/(xq+zq)) - 2*yq*zq/(xq*yq+yq*zq+zq*xq+yq*zq) > -1e-12).all())
# o10 China 2000: sign of a+b-2R-2r for a<=b<=c
srt = np.sort(T, 1); E10 = tri(srt)
f10 = E10['a'] + E10['b'] - 2*E10['R'] - 2*E10['r']
C10 = E10['C']; ok10 = np.abs(C10 - np.pi/2) > 1e-6
true("O10 sign f = sign(90-C)", (np.sign(f10[ok10]) == np.sign(np.pi/2 - C10[ok10])).all())
fac = (np.cos(C10/2) - np.sin(C10/2))*(2*np.cos((E10['B'] - E10['A'])/2) - np.cos(C10/2) - np.sin(C10/2))
true("O10 factorisation", (np.abs(f10/(2*E10['R']) - fac)).max() < 1e-7)
true("O10 second factor > 0", ((2*np.cos((E10['B'] - E10['A'])/2) - np.cos(C10/2) - np.sin(C10/2)) > 0).all())
close("O10 right triangle 3-4-5: f=0", 3 + 4 - 5 - 2*1, 0)

finish()
