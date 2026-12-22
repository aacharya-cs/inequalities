import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section 3 (geometric inequalities): c3geomineq-01 .. 20

T = triangles()
k = 40000
ob = np.column_stack([np.ones(k), rng.uniform(0.01, 0.7, k), rng.uniform(0.01, 0.7, k)])
ob = ob[ob[:, 1] + ob[:, 2] > 1.0001]
T = np.vstack([T, ob])
a, b, c = T.T
s = (a+b+c)/2; x, y, z = s-a, s-b, s-c
D = np.sqrt(s*x*y*z); R = a*b*c/(4*D); r = D/s
A = np.arccos(np.clip((b*b+c*c-a*a)/(2*b*c), -1, 1)); B = np.arccos(np.clip((c*c+a*a-b*b)/(2*c*a), -1, 1)); C = np.pi - A - B
Q = (a-b)**2 + (b-c)**2 + (c-a)**2
ra, rb, rc = D/x, D/y, D/z; ha, hb, hc = 2*D/a, 2*D/b, 2*D/c
true("samples include obtuse triangles", (np.maximum(np.maximum(A, B), C) > np.pi/2).sum() > 10000)
true("samples include near-degenerate ones", (r/R < 1e-3).sum() > 100)
def allge(name, v, tol=1e-9): true(name, (v > -tol).all(), f"min={v.min():.3e}")

X, Y, Z = sp.symbols('x y z', positive=True)
p, q, e = X+Y+Z, X*Y+Y*Z+Z*X, X*Y*Z
Rs, rs, ss = sp.symbols('R r s', positive=True)

# 01 testbed
allge("T01 4sqrt3 Delta <= 9abc/(a+b+c)", (9*a*b*c/(a+b+c) - 4*np.sqrt(3)*D) / (a*a+b*b+c*c))
close("T01 equilateral", 4*np.sqrt(3)*np.sqrt(3)/4, 3)
ident("T01 (x+y)(y+z)(z+x) = pq - xyz", (X+Y)*(Y+Z)*(Z+X) - (p*q - e))
chk("T01 xyz <= pq/9", lambda x,y,z: (x+y+z)*(x*y+y*z+z*x)/9 - x*y*z, pos3())
chk("T01 q^2 >= 3 p xyz", lambda x,y,z: (x*y+y*z+z*x)**2 - 3*(x+y+z)*x*y*z, pos3())
chk("T01 squared form 27 prod^2 >= 64 p^3 xyz", lambda x,y,z: 27*((x+y)*(y+z)*(z+x))**2 - 64*(x+y+z)**3*x*y*z, pos3())
true("T01 R,r,s reading 9abc/(2s) = 18Rr", (np.abs(9*a*b*c/(2*s) - 18*R*r) / (R*r)).max() < 1e-8)
allge("T01 chain 9abc/sum a <= 3(abc)^(2/3)", (3*(a*b*c)**(2/3) - 9*a*b*c/(a+b+c)) / (a*a))
allge("T01 chain 3(abc)^(2/3) <= ab+bc+ca", (a*b+b*c+c*a - 3*(a*b*c)**(2/3)) / (a*a))
# 02
chk("T02 sum 1/(b+c-a)^2 >= sum 1/(ab)", lambda a,b,c: (1/(b+c-a)**2+1/(c+a-b)**2+1/(a+b-c)**2 - (1/(a*b)+1/(b*c)+1/(c*a)))*(a*a+b*b+c*c), triangles())
allge("T02 on the sample set", (1/(b+c-a)**2+1/(c+a-b)**2+1/(a+b-c)**2 - (1/(a*b)+1/(b*c)+1/(c*a)))*(a*b))
chk("T02 Ravi: (y+z)(z+x) >= 4z sqrt(xy)", lambda x,y,z: (y+z)*(z+x) - 4*z*np.sqrt(x*y), pos3())
chk("T02 sum w sqrt(uv) <= uv+vw+wu", lambda u,v,w: (u*v+v*w+w*u) - (w*np.sqrt(u*v)+u*np.sqrt(v*w)+v*np.sqrt(w*u)), pos3())
close("T02 equilateral equality", 3/(1.0)**2, 3/(1.0*1.0))
close("T02 (1,1,3) left 11/9", 1/9+1/9+1/1, 11/9)
close("T02 (1,1,3) right 5/3", 1+1/3+1/3, 5/3)
true("T02 (1,1,3) fails", 11/9 < 5/3)
# 03
allge("T03 r_a+r_b+r_c >= sqrt3 s", (ra+rb+rc - np.sqrt(3)*s) / s)
true("T03 sum r_a = 4R+r", (np.abs(ra+rb+rc - 4*R - r) / R).max() < 1e-7)
# 04
ident("T04 Schur t=1 expansion", X*(X-Y)*(X-Z) + Y*(Y-Z)*(Y-X) + Z*(Z-X)*(Z-Y) - (p**3 - 4*p*q + 9*e))
Dl = sp.sqrt(p*e); R_ = (Y+Z)*(Z+X)*(X+Y)/(4*Dl); r_ = Dl/p
ident("T04 s(s^2-16Rr+5r^2) = p^3-4pq+9xyz", p*(p**2 - 16*R_*r_ + 5*r_**2) - (p**3 - 4*p*q + 9*e))
allge("T04 Gerretsen lower on samples", (s*s - 16*R*r + 5*r*r) / (s*s))
# 05 testbed
chk("T05 sum sec(A/2) >= 2sqrt3", lambda A,B,C: 1/np.cos(A/2)+1/np.cos(B/2)+1/np.cos(C/2) - 2*np.sqrt(3), triangle_angles())
tt = np.linspace(1e-4, np.pi/2 - 1e-4, 20001)
true("T05 sec'' = sec(tan^2+sec^2) > 0 on (0,pi/2)", (1/np.cos(tt)*(np.tan(tt)**2 + 1/np.cos(tt)**2) > 0).all())
chk("T05 var sum csc(A/2) >= 6", lambda A,B,C: 1/np.sin(A/2)+1/np.sin(B/2)+1/np.sin(C/2) - 6, triangle_angles())
chk("T05 var sum cos(A/2) <= 3sqrt3/2", lambda A,B,C: 1.5*np.sqrt(3) - (np.cos(A/2)+np.cos(B/2)+np.cos(C/2)), triangle_angles())
# 06
allge("T06 sum sqrt a <= 3 3^(1/4) sqrt R", (3*3**0.25*np.sqrt(R) - np.sqrt(a) - np.sqrt(b) - np.sqrt(c)) / np.sqrt(R))
tq = sp.symbols('tq', positive=True)
ident("T06 g'' formula for sqrt(sin)", sp.diff(sp.sqrt(sp.sin(tq)), tq, 2) + (1 + sp.sin(tq)**2) / (4*sp.sin(tq)**sp.Rational(3, 2)))
close("T06 constant 3 sqrt(2) (3/4)^(1/4) = 3 * 3^(1/4)", 3*np.sqrt(2)*(0.75)**0.25, 3*3**0.25)
# 07 sinc
t = sp.symbols('t', positive=True); f = sp.sin(t)/t
beta = sp.diff(f, t).subs(t, sp.pi/3)
ident("T07 beta = 3(pi-3sqrt3)/(2pi^2)", beta - 3*(sp.pi - 3*sp.sqrt(3))/(2*sp.pi**2))
ident("T07 f(pi/3) = 3sqrt3/(2pi)", f.subs(t, sp.pi/3) - 3*sp.sqrt(3)/(2*sp.pi))
f2pi = sp.diff(f, t, 2).subs(t, sp.pi)
ident("T07 f''(pi) = 2/pi^2", f2pi - 2/sp.pi**2)
true("T07 f''(pi/3) < 0", float(sp.diff(f, t, 2).subs(t, sp.pi/3)) < 0)
bt = float(beta); f3 = float(f.subs(t, sp.pi/3))
true("T07 -2beta in (0, sqrt3/2)", 0 < -2*bt < np.sqrt(3)/2, f"{-2*bt:.4f}")
tt = np.linspace(1e-7, np.pi, 400001)
phi = tt*(f3 + bt*(tt - np.pi/3)) - np.sin(tt)
true("T07 phi >= 0 on (0,pi)", (phi > -1e-12).all(), f"min={phi.min():.2e}")
ident("T07 phi(pi) = pi - 3sqrt3/2", (sp.pi*(f.subs(t, sp.pi/3) + beta*(sp.pi - sp.pi/3))) - (sp.pi - 3*sp.sqrt(3)/2))
ident("T07 (t f)' = cos t", sp.diff(t*f, t) - sp.cos(t))
chk("T07 sum sinA/A <= 9sqrt3/(2pi)", lambda A,B,C: 9*np.sqrt(3)/(2*np.pi) - (np.sin(A)/A + np.sin(B)/B + np.sin(C)/C), triangle_angles())
# 08
chk("T08 sum sin^2(A/2) >= 3/4", lambda A,B,C: np.sin(A/2)**2+np.sin(B/2)**2+np.sin(C/2)**2 - 0.75, triangle_angles())
true("T08 sum sin^2(A/2) = 1 - r/(2R)", (np.abs(np.sin(A/2)**2+np.sin(B/2)**2+np.sin(C/2)**2 - (1 - r/(2*R)))).max() < 1e-7)
true("T08 sin^2(t/2) not convex on (0,pi)", np.cos(2.0)/2 < 0)
# 09 testbed
allge("T09 abc >= 24 sqrt3 r^3", (a*b*c - 24*np.sqrt(3)*r**3) / (a*b*c))
allge("T09 abc <= 3 sqrt3 R^3", (3*np.sqrt(3)*R**3 - a*b*c) / R**3)
close("T09 equilateral r=1", (2*np.sqrt(3))**3, 24*np.sqrt(3))
eps = 1e-6; aa, bb, cc = 1, 1, eps; ss_ = (aa+bb+cc)/2; DD = np.sqrt(ss_*(ss_-aa)*(ss_-bb)*(ss_-cc))
true("T09 (1,1,eps): R -> 1/2, abc -> 0", abs(aa*bb*cc/(4*DD) - 0.5) < 1e-6 and aa*bb*cc < 1e-5)
# 10
allge("T10 abc/(a+b+c) >= 4r^2", (a*b*c/(a+b+c) - 4*r*r) / (R*r))
allge("T10 abc/(a+b+c) <= R^2", (R*R - a*b*c/(a+b+c)) / (R*R))
# 11
S11 = a*a/(hb*hc) + b*b/(hc*ha) + c*c/(ha*hb)
true("T11 sum = 2R/r", (np.abs(S11 - 2*R/r) / (R/r)).max() < 1e-7)
allge("T11 sum >= 4", S11 - 4)
# 12
u = np.sin(A/2)
allge("T12 R/r >= 1/(2u(1-u))", (R/r - 1/(2*u*(1-u))) / (R/r), 1e-8)
iso = np.linspace(0.05, np.pi - 0.05, 200); Bi = (np.pi - iso)/2
lhs = 1/(4*np.sin(iso/2)*np.sin(Bi/2)**2); rhs = 1/(2*np.sin(iso/2)*(1 - np.sin(iso/2)))
true("T12 equality for b=c", np.abs(lhs - rhs).max() < 1e-9)
close("T12 A=90 gives 1+sqrt2", 1/(2*np.sqrt(0.5)*(1 - np.sqrt(0.5))), 1 + np.sqrt(2))
close("T12 A=60 gives 2", 1/(2*0.5*0.5), 2)
# 13 testbed
allge("T13 HF k=1", (a*a+b*b+c*c - 4*np.sqrt(3)*D - Q) / (a*a+b*b+c*c))
def hf_gap(aa, bb, cc, kk):
    ss_ = (aa+bb+cc)/2; DD = np.sqrt(ss_*(ss_-aa)*(ss_-bb)*(ss_-cc))
    return aa*aa+bb*bb+cc*cc - 4*np.sqrt(3)*DD - kk*((aa-bb)**2+(bb-cc)**2+(cc-aa)**2)
true("T13 k=1.01 fails at (1,1,0.001)", hf_gap(1, 1, 1e-3, 1.01) < 0)
close("T13 (2,1,1): sum a^2 = 6, Q = 2", 6/2, 3)
allge("T13 var: ab+bc+ca >= 4sqrt3 Delta + Q/2", (a*b+b*c+c*a - 4*np.sqrt(3)*D - Q/2) / (a*a+b*b+c*c))
ss2 = (2+1e-3)/2; DD2 = np.sqrt(ss2*(ss2-1)**2*(ss2-1e-3))
true("T13 var: k=0.51 fails for ab+bc+ca", (1 + 2e-3) - 4*np.sqrt(3)*DD2 - 0.51*2*(1-1e-3)**2 < 0)
# 14
allge("T14 sum cot >= sqrt3 + Q/(4Delta)", (1/np.tan(A) + 1/np.tan(B) + 1/np.tan(C) - np.sqrt(3) - Q/(4*D)) * D / (a*a+b*b+c*c), 1e-8)
# 15
allge("T15 (a+b+c)^2 >= 12sqrt3 Delta + 2Q", ((a+b+c)**2 - 12*np.sqrt(3)*D - 2*Q) / (a+b+c)**2)
ee = 1e-3; ss3 = (2+ee)/2; DD3 = np.sqrt(ss3*(ss3-1)**2*(ss3-ee))
true("T15 k=2.01 fails at (1,1,0.001)", (2+ee)**2 - 12*np.sqrt(3)*DD3 - 2.01*2*(1-ee)**2 < 0)
# 16
OI2 = R*R - 2*R*r; IH2 = 4*R*R + 4*R*r + 3*r*r - s*s
true("T16 8 OI^2 = Q + 2 IH^2", (np.abs(8*OI2 - Q - 2*IH2) / (R*R)).max() < 1e-7)
ident("T16 identity in R,r,s", 8*(Rs**2 - 2*Rs*rs) - (2*ss**2 - 6*rs**2 - 24*Rs*rs) - 2*(4*Rs**2 + 4*Rs*rs + 3*rs**2 - ss**2))
a_, b_, c_ = Y+Z, Z+X, X+Y
ident("T16 Q = 2s^2 - 6r^2 - 24Rr (Ravi)", (a_-b_)**2+(b_-c_)**2+(c_-a_)**2 - (2*p**2 - 6*r_**2 - 24*R_*r_))
allge("T16 R - 2r >= Q/(8R)", (R - 2*r - Q/(8*R)) / R)
ss4 = (2+ee)/2; DD4 = np.sqrt(ss4*(ss4-1)**2*(ss4-ee)); R4 = ee/(4*DD4); r4 = DD4/ss4
true("T16 ratio OI^2/(Q/8) -> 1 at (1,1,eps)", abs((R4*R4 - 2*R4*r4) / (2*(1-ee)**2/8) - 1) < 1e-2)
# 17 decoy
s5 = 4.0; D5 = np.sqrt(4*2*1*1)
true("T17 (2,3,3): r_a < h_a", D5/2 < 2*D5/2, f"r_a={D5/2:.4f}, h_a={2*D5/2:.4f}")
close("T17 (2,3,3) Delta = 2sqrt2", D5, 2*np.sqrt(2))
true("T17 termwise r_a >= h_a fails on samples", (ra < ha).any())
allge("T17 h_a <= (r_b+r_c)/2", ((rb + rc)/2 - ha) / (ra+rb+rc))
allge("T17 sum r_a >= sum h_a", (ra+rb+rc - ha-hb-hc) / (ra+rb+rc))
# 18 decoy
sec = lambda u: 1/np.cos(u)
v18 = sec(np.radians(100)) + 2*sec(np.radians(40))
true("T18 (100,40,40): sum sec < 6", v18 < 6, f"{v18:.4f}")
chk("T18 acute: sum sec >= 6", lambda A,B,C: sec(A)+sec(B)+sec(C) - 6, triangle_angles(acute=True))
ee = 1e-6; true("T18 obtuse family unbounded below", sec(np.pi/2 + ee) + 2*sec(np.pi/4 - ee/2) < -1e5)
# 19
allge("T19 R/(2r) >= sum a^2/sum ab", R/(2*r) - (a*a+b*b+c*c)/(a*b+b*c+c*a))
ident("T19 expansion", Rs*(ss**2 + rs**2 + 4*Rs*rs) - 4*rs*(ss**2 - rs**2 - 4*Rs*rs) - ((Rs - 4*rs)*ss**2 + 4*Rs**2*rs + 17*Rs*rs**2 + 4*rs**3))
ident("T19 Gerretsen substitution", (Rs - 4*rs)*(4*Rs**2 + 4*Rs*rs + 3*rs**2) + 4*Rs**2*rs + 17*Rs*rs**2 + 4*rs**3 - 4*(Rs - 2*rs)*(Rs**2 + rs**2))
allge("T19 sum ab >= 18Rr", (a*b+b*c+c*a - 18*R*r) / (a*b+b*c+c*a))
allge("T19 Q/(16Rr) >= Q/(2 sum ab)", (Q/(16*R*r) - Q/(2*(a*b+b*c+c*a))) * r / R)
# 20
allge("T20 Delta <= 3sqrt3/4 R^2", (3*np.sqrt(3)/4*R*R - D) / (R*R))

# ---- Olympiad problems o1..o5 ----
def rel(u, w): return np.abs(u - w) / np.maximum(1, np.abs(w))
# o1 Italy TST 2005
allge("O1(a) sum of centroid distances >= 3r", ((ha + hb + hc)/3 - 3*r) / r)
close("O1(a) equilateral equality", 3*(math.sqrt(3)/2)/3, 3*(math.sqrt(3)/6))
# (b) random points of the triangle: sum of distances >= shortest altitude; equality at the vertex opposite the longest side
uu = rng.uniform(0, 1, (len(a), 3)); uu = uu / uu.sum(1, keepdims=True)      # barycentric
da_, db_, dc_ = uu[:, 0]*ha, uu[:, 1]*hb, uu[:, 2]*hc                       # distances to the sides
true("O1(b) area identity a d_a + b d_b + c d_c = 2 Delta", rel(a*da_ + b*db_ + c*dc_, 2*D).max() < 1e-9)
hmin = np.minimum(np.minimum(ha, hb), hc)
allge("O1(b) d_a+d_b+d_c >= h_min", (da_ + db_ + dc_ - hmin) / hmin)
true("O1(b) vertex opposite the longest side attains h_min", rel(np.where(a >= np.maximum(b, c), ha, np.where(b >= c, hb, hc)), hmin).max() < 1e-12)
# o2 Turkey 2005
allge("O2 sum 1/a^2 <= 1/(4r^2)", (1/(4*r*r) - (1/a**2 + 1/b**2 + 1/c**2)) * r*r)
ident("O2 sum 1/(4yz) = (x+y+z)/(4xyz)", 1/(4*Y*Z) + 1/(4*Z*X) + 1/(4*X*Y) - (X+Y+Z)/(4*X*Y*Z))
ident("O2 a^2 - 4yz = (y-z)^2", (Y+Z)**2 - 4*Y*Z - (Y-Z)**2)
allge("O2 sharpens e3-07: sum 1/a^2 >= sum 1/ab", (1/a**2 + 1/b**2 + 1/c**2 - 1/(a*b) - 1/(b*c) - 1/(c*a)) * r*r)
# o3 Moldova TST 2005: two independent triangles
perm = rng.permutation(len(a)); a1, b1, c1, r1 = a[perm], b[perm], c[perm], r[perm]
allge("O3 sum a/a1 <= 3R/(2 r1)", (3*R/(2*r1) - (a/a1 + b/b1 + c/c1)) / (3*R/(2*r1)))
allge("O3 link sum a^2 <= 9R^2", (9*R*R - (a*a + b*b + c*c)) / (R*R))
close("O3 equilateral pair equality", 3*1/2, 3*(1/math.sqrt(3))/(2*(math.sqrt(3)/6*2)))
# o4 Sharygin 2008 P18
F4 = a*a + b*b + c*c - 0.5*(np.abs(a-b) + np.abs(b-c) + np.abs(c-a))**2 - 4*np.sqrt(3)*D
allge("O4 inequality", F4 / (a*a + b*b + c*c))
srt = np.sort(T, 1)[:, ::-1]; A4, B4, C4 = srt.T          # A4 >= B4 >= C4
s4 = srt.sum(1)/2; D4 = np.sqrt(s4*(s4-A4)*(s4-B4)*(s4-C4)); Bang = np.arccos(np.clip((A4**2 + C4**2 - B4**2)/(2*A4*C4), -1, 1))
F4s = A4**2 + B4**2 + C4**2 - 2*(A4 - C4)**2 - 4*np.sqrt(3)*D4
true("O4 identity = 4ac(1-cos(B-60))", (np.abs(F4s - 4*A4*C4*(1 - np.cos(Bang - np.pi/3))) / (A4*C4)).max() < 1e-7)
allge("O4 stronger than HF: 2(a-c)^2 >= sum (a-b)^2", (2*(A4 - C4)**2 - ((A4-B4)**2 + (B4-C4)**2 + (A4-C4)**2)) / A4**2)
close("O4 equality at (8,7,3)", 64 + 49 + 9 - 2*25 - 4*math.sqrt(3)*math.sqrt(9*1*2*6), 0)
close("O4 (8,7,3) has middle angle 60", math.degrees(math.acos((64 + 9 - 49)/(2*8*3))), 60)
# o5 India TST 2006
Qf = (4*a*a - (b-c)**2)*(4*b*b - (c-a)**2)*(4*c*c - (a-b)**2)
v5 = np.log(R/(2*r)) - 2*np.log(64*(a*b*c)**2/Qf)
allge("O5 inequality (log form)", v5)
ident("O5 4a^2-(b-c)^2 = (3y+z)(y+3z) = 3a^2+4yz", 4*(Y+Z)**2 - ((Z+X) - (X+Y))**2 - (3*Y+Z)*(Y+3*Z))
ident("O5 (3y+z)(y+3z) = 3(y+z)^2+4yz", (3*Y+Z)*(Y+3*Z) - 3*(Y+Z)**2 - 4*Y*Z)
true("O5 R/(2r) = abc/(8xyz)", rel(R/(2*r), a*b*c/(8*x*y*z)).max() < 1e-6)
chk("O5 weighted AM-GM 3u+4v >= 16 (u/4)^(3/4) v^(1/4)", lambda u, v: 3*u + 4*v - 16*(u/4)**0.75*v**0.25, pos(2))
close("O5 equilateral equality", math.log(1.0), 2*math.log(64*8**2/(16**3)))

finish()
