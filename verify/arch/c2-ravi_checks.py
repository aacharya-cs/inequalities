import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
"""Checks for the archetypes of section c2-ravi (chapters/arch/c2-ravi.tex)."""
x, y, z = sp.symbols('x y z', real=True)
a, b, c = sp.symbols('a b c', real=True)
RAVI = {a: y + z, b: z + x, c: x + y}
def rv(e): return sp.expand(e.subs(RAVI, simultaneous=True))
p_, q_, r_ = x + y + z, x*y + y*z + z*x, x*y*z
TRI = triangles()                       # sides from positive Ravi variables (incl. near-degenerate)
def per(T, s): return T * (s / T.sum(1, keepdims=True))
POS = pos3()

# ---- T 01: perimeter 2: 16/9 <= sum a^3 + 3abc < 2
T2 = per(TRI, 2)
f01 = lambda A, B, C: A**3 + B**3 + C**3 + 3*A*B*C
true("01 strict upper", (f01(*T2.T) < 2).all())
chk("01 lower 16/9", lambda A, B, C: f01(A, B, C) - 16/9, T2)
ident("01 identity (s=1, a=1-x)", sp.expand(f01(1 - x, 1 - y, 1 - z).subs(z, 1 - x - y) - (2 - 6*x*y*(1 - x - y))))
close("01 equilateral", f01(2/3, 2/3, 2/3), 16/9)
close("01 fails without triangle", f01(1.9, .05, .05), 6.87, 1e-3)
close("01 sup at (1,1,0)", f01(1, 1, 1e-9), 2, 1e-8)
ident("01 var sum a^2 + 2abc", sp.expand(((1-x)**2 + (1-y)**2 + (1-z)**2 + 2*(1-x)*(1-y)*(1-z)).subs(z, 1-x-y) - (2 - 2*x*y*(1-x-y))))

# ---- 02, 03
chk("02", lambda A, B, C: 1/(B+C-A) + 1/(C+A-B) + 1/(A+B-C) - 1/A - 1/B - 1/C, TRI)
chk("03", lambda A, B, C: A/(B+C-A) + B/(C+A-B) + C/(A+B-C) - (B+C-A)/A - (C+A-B)/B - (A+B-C)/C, TRI)

# ---- 04 a,b,c in (0,1), sum 2
Ssum2 = per(POS, 2); Ssum2 = Ssum2[(Ssum2 < 1).all(1)]
f04 = lambda A, B, C: A*B + B*C + C*A - A*B*C
chk("04 > 1", lambda A, B, C: f04(A, B, C) - 1, Ssum2, tol=0)
chk("04 <= 28/27", lambda A, B, C: 28/27 - f04(A, B, C), Ssum2)
ident("04 identity", sp.expand(f04(1 - x, 1 - y, 1 - z).subs(z, 1 - x - y) - (1 + x*y*(1 - x - y))))
true("04 samples are triangles", ((Ssum2.sum(1, keepdims=True) - 2*Ssum2) > 0).all())
close("04 equality 2/3", f04(2/3, 2/3, 2/3), 28/27)

# ---- T 05: 7/32 < sym a^2 b / s^3 < 1/4
g05 = lambda A, B, C: (A*A*(B+C) + B*B*(C+A) + C*C*(A+B)) / (A+B+C)**3
true("05 strict both sides", ((g05(*TRI.T) > 7/32) & (g05(*TRI.T) < 1/4)).all())
ident("05 pqr form", rv(a*a*(b+c) + b*b*(c+a) + c*c*(a+b)) - sp.expand(2*p_**3 - p_*q_ + 3*r_))
ident("05 lower reduces to Schur+3r", sp.expand(rv(a*a*(b+c)+b*b*(c+a)+c*c*(a+b)) - sp.Rational(7, 32)*rv((a+b+c)**3)) - sp.expand((p_**3 - 4*p_*q_ + 12*r_)/4))
close("05 at (1,1,1)", g05(1, 1, 1), 2/9); close("05 at (1,1,2)", g05(1, 1, 2), 7/32); close("05 at (1,1,0)", g05(1, 1, 0), 1/4)
close("05 near (1,1,2)", g05(1+1e-7, 1+1e-7, 2), 7/32, 1e-6); close("05 near (1,1,0)", g05(1+1e-7, 1+1e-7, 2e-7), 1/4, 1e-6)
true("05 lower fails without triangle", g05(1, 1e-9, 1e-9) < 7/32)

# ---- 06
f06 = lambda A, B, C: (B+C-A)*(A-B)*(A-C) + (C+A-B)*(B-C)*(B-A) + (A+B-C)*(C-A)*(C-B)
chk("06", f06, TRI)
ident("06 = 2 Schur(x,y,z)", rv(f06(a, b, c)) - 2*sp.expand(x*(x-y)*(x-z) + y*(y-z)*(y-x) + z*(z-x)*(z-y)))
close("06 fails at (3,1,1)", f06(3, 1, 1), -4)

# ---- 07 quartic for all reals
F07 = a**4 + b**4 + c**4 + 8*(a*a*b*b + b*b*c*c + c*c*a*a) - 3*(a**3*b + a*b**3 + b**3*c + b*c**3 + c**3*a + c*a**3) - 3*a*b*c*(a+b+c)
ident("07 = cyc (b+c-a)^2(a-b)(a-c)", F07 - ((b+c-a)**2*(a-b)*(a-c) + (c+a-b)**2*(b-c)*(b-a) + (a+b-c)**2*(c-a)*(c-b)))
ident("07 Ravi = 4 Schur2", rv(F07) - 4*sp.expand(x**2*(x-y)*(x-z) + y**2*(y-z)*(y-x) + z**2*(z-x)*(z-y)))
ident("07 Schur2 SOS", 2*(x**2*(x-y)*(x-z) + y**2*(y-z)*(y-x) + z**2*(z-x)*(z-y)) - ((x-y)**2*(x+y-z)**2 + (y-z)**2*(y+z-x)**2 + (z-x)**2*(z+x-y)**2))
f07 = sp.lambdify((a, b, c), F07, 'numpy')
chk("07 all reals", f07, np.vstack([reals(3), reals(3, s=0.1)]))
for trip in [(1, 1, 1), (1, 1, 2), (-1, -1, -2), (3, 6, 3)]:
    close(f"07 equality {trip}", f07(*trip), 0)

# ---- T 08: sqrt2 sqrt(s) < sum sqrt a <= sqrt3 sqrt(s)
g08 = lambda A, B, C: (np.sqrt(A) + np.sqrt(B) + np.sqrt(C)) / np.sqrt(A + B + C)
G = g08(*TRI.T)
true("08 strict lower sqrt2", (G > math.sqrt(2)).all()); true("08 upper sqrt3", (G <= math.sqrt(3) + 1e-12).all())
close("08 near (1,1,0)", g08(1, 1, 1e-12), math.sqrt(2), 1e-5)
close("08 at (1,1,2)", g08(1, 1, 2), (2 + math.sqrt(2))/2)
true("08 without triangle below sqrt2", g08(1, 1e-6, 1e-6) < math.sqrt(2))
for kk in [2, 3, 5]:
    Gk = (TRI**(1/kk)).sum(1) / TRI.sum(1)**(1/kk)
    true(f"08 var k={kk}", (Gk > 2**(1 - 1/kk)).all())

# ---- 09 perimeter 2: 1 < ab+bc+ca <= 4/3
f09 = lambda A, B, C: A*B + B*C + C*A
true("09 > 1", (f09(*T2.T) > 1).all()); chk("09 <= 4/3", lambda A, B, C: 4/3 - f09(A, B, C), T2)
ident("09 identity", sp.expand(f09(1-x, 1-y, 1-z).subs(z, 1-x-y) - (1 + (x*y + y*(1-x-y) + (1-x-y)*x))))
close("09 near (0,1,1)", f09(1e-9, 1, 1), 1, 1e-8)

# ---- 10 polygon
ok = True
for n in range(3, 9):
    Pn = np.exp(rng.uniform(-5, 3, (60000, n))); S = Pn.sum(1, keepdims=True)
    Pn = Pn[(Pn < S/2).all(1)]; S = Pn.sum(1, keepdims=True)
    ok &= bool(((Pn/(S - Pn)).sum(1) < 2).all()) and len(Pn) > 100
true("10 polygon sum < 2 (n=3..8)", ok)
for n in [3, 5, 8]:
    dl = 1e-7; arr = np.array([1, 1] + [dl]*(n-2)); S = arr.sum()
    close(f"10 sharp n={n}", (arr/(S - arr)).sum(), 2, 1e-5)

# ---- T 11: prod(a^2+b^2-c^2) <= a^2 b^2 c^2 for all positives
f11 = lambda A, B, C: (A*A*B*B*C*C - (A*A+B*B-C*C)*(B*B+C*C-A*A)*(C*C+A*A-B*B)) / (A*A+B*B+C*C)**3
chk("11 positives", f11, POS); chk("11 triangles", f11, TRI)
X_, Y_, Z_ = sp.symbols('X Y Z', positive=True)
ident("11 Ravi on squares", sp.expand((Y_+Z_)*(Z_+X_)*(X_+Y_) - 8*X_*Y_*Z_) - sp.expand(X_*(Y_-Z_)**2 + Y_*(Z_-X_)**2 + Z_*(X_-Y_)**2))
At = triangle_angles(); At = At[(At > 1e-3).all(1)]
sA = np.sin(At)
true("11 = cos product <= 1/8", np.allclose((sA[:,0]**2+sA[:,1]**2-sA[:,2]**2)*(sA[:,1]**2+sA[:,2]**2-sA[:,0]**2)*(sA[:,2]**2+sA[:,0]**2-sA[:,1]**2), 8*(sA**2).prod(1)*np.cos(At).prod(1)))

# ---- 12
S3 = per(POS, 3)
chk("12", lambda A, B, C: 1 - (B+C-A)*(C+A-B)*(A+B-C), S3)

# ---- 13 prod(b^2+c^2-a^2) <= prod(b+c-a)^2, all positives
f13 = lambda A, B, C: (((B+C-A)*(C+A-B)*(A+B-C))**2 - (B*B+C*C-A*A)*(C*C+A*A-B*B)*(A*A+B*B-C*C)) / (A+B+C)**6
chk("13 positives", f13, POS); chk("13 triangles", f13, TRI)
ident("13 pairwise identity", sp.expand((a+b-c)**2*(a-b+c)**2 - (c*c+a*a-b*b)*(a*a+b*b-c*c) - 2*(b-c)**2*(b*b+c*c-a*a)))
true("13 strict at degenerate a=b+c", f13(2., 1., 1.) > 0 and f13(5., 2., 3.) > 0)

# ---- 14 3(a+b+c) prod(b+c-a) <= (ab+bc+ca)^2 for all positives
f14 = lambda A, B, C: ((A*B + B*C + C*A)**2 - 3*(A+B+C)*(B+C-A)*(C+A-B)*(A+B-C)) / (A+B+C)**4
chk("14 positives", f14, POS); chk("14 triangles", f14, TRI)
ident("14 Ravi lhs", rv(3*(a+b+c)*(b+c-a)*(c+a-b)*(a+b-c)) - sp.expand(48*p_*r_))
ident("14 Ravi q", rv(a*b + b*c + c*a) - sp.expand(p_**2 + q_))
close("14 equality", 9 - 3*3*1, 0)

# ---- 15 decoy
true("15 counterexample (3,4,5)", 6**2 + 4**2 + 2**2 == 56 and 56 > 50)
ident("15 true relation", ((b+c-a)**2 + (c+a-b)**2 + (a+b-c)**2) - (a*a + b*b + c*c) - ((a-b)**2 + (b-c)**2 + (c-a)**2))
chk("15 >= for all reals", lambda A, B, C: (B+C-A)**2 + (C+A-B)**2 + (A+B-C)**2 - A*A - B*B - C*C, reals(3))

# ---- 16
chk("16", lambda X, Y, Z: (X+Y)**2 + (Y+Z)**2 + (Z+X)**2 - 4*np.sqrt(3*X*Y*Z*(X+Y+Z)), POS)
ident("16 lhs = 2p^2-2q", sp.expand((x+y)**2 + (y+z)**2 + (z+x)**2 - (2*p_**2 - 2*q_)))
chk("16 q^2 >= 3pr", lambda X, Y, Z: (X*Y+Y*Z+Z*X)**2 - 3*(X+Y+Z)*X*Y*Z, POS)

# ---- 17
sx = (a+b+c)/2
ident("17 identity", sp.expand(a*a*(sx-a) + b*b*(sx-b) + c*c*(sx-c) - a*b*c - 4*(sx-a)*(sx-b)*(sx-c)))
true("17 strict on triangles", (((TRI**2)*(TRI.sum(1, keepdims=True)/2 - TRI)).sum(1) > TRI.prod(1)).all())
chk("17 upper (IMO 1964 form)", lambda A, B, C: 1.5*A*B*C - (A*A*((A+B+C)/2 - A) + B*B*((A+B+C)/2 - B) + C*C*((A+B+C)/2 - C)), TRI)

# ---- 18
chk("18", lambda A, B, C: A + B + C - np.sqrt(A*(B+C-A)) - np.sqrt(B*(C+A-B)) - np.sqrt(C*(A+B-C)), TRI)

# ---- 19
chk("19", lambda A, B, C: A/np.sqrt(B+C-A) + B/np.sqrt(C+A-B) + C/np.sqrt(A+B-C) - np.sqrt(3*(A+B+C)), TRI)
close("19 equality", 3*2/math.sqrt(2), math.sqrt(3*6))
ident("19 sum a(b+c-a) = 4q in Ravi", rv(a*(b+c-a) + b*(c+a-b) + c*(a+b-c)) - 4*q_)

# ======== Olympiad problems (c2ravi-o*) ========
# o2 Romania 2004
chk("o2 (a) sqrt sides triangle", lambda A, B, C: np.sqrt(A)+np.sqrt(B)-np.sqrt(C), TRI)
chk("o2 (b) left", lambda A, B, C: A+B+C - np.sqrt(A*B) - np.sqrt(B*C) - np.sqrt(C*A), TRI)
true("o2 (b) right strict", (2*(np.sqrt(TRI[:, 0]*TRI[:, 1]) + np.sqrt(TRI[:, 1]*TRI[:, 2]) + np.sqrt(TRI[:, 2]*TRI[:, 0])) - TRI.sum(1) > 0).all())
ident("o2 Ravi on roots", sp.expand(2*((y+z)*(z+x)+(z+x)*(x+y)+(x+y)*(y+z)) - ((y+z)**2+(z+x)**2+(x+y)**2) - 4*(x*y+y*z+z*x)))
close("o2 constant 2 sharp at (1,1,0)", (1+1+1e-12)/(2*(1+2*1e-6)), 1, 1e-5)
# o3 China Northern 2007: a+b+c=3 triangle, min a^2+b^2+c^2+4abc/3 = 13/3
T3 = per(TRI, 3)
chk("o3 >= 13/3", lambda A, B, C: A*A+B*B+C*C + 4*A*B*C/3 - 13/3, T3)
s3 = sp.Rational(3, 2)
ident("o3 collapse", sp.expand(((s3-x)**2+(s3-y)**2+(s3-z)**2 + sp.Rational(4, 3)*(s3-x)*(s3-y)*(s3-z)).subs(z, s3-x-y) - (sp.Rational(9, 2) - sp.Rational(4, 3)*x*y*(s3-x-y))))
close("o3 equilateral", 3 + 4/3, 13/3)
# o4 APMO 1992: differences preserved, perimeter halves
A_, B_, C_ = sp.symbols('A B C', real=True)
X_, Y_, Z_ = (-A_+B_+C_)/2, (A_-B_+C_)/2, (A_+B_-C_)/2
ident("o4 Y-X = A-B", Y_ - X_ - (A_ - B_)); ident("o4 perimeter halves", X_ + Y_ + Z_ - (A_+B_+C_)/2)
def step4(v): A0, B0, C0 = v; return ((-A0+B0+C0)/2, (A0-B0+C0)/2, (A0+B0-C0)/2)
v = (1.0, 1.01, 1.0); k4 = 0
while min(v) > 0 and k4 < 100: v = step4(v); k4 += 1
true("o4 non-equilateral dies", k4 < 100, f"{k4} steps")
# o5 Romania TST 2001
chk("o5 RomaniaTST2001", lambda A, B, C: np.sqrt(A*B*C)*(np.sqrt(A)+np.sqrt(B)+np.sqrt(C)) - ((-A+B+C)*(A-B+C) + (A-B+C)*(A+B-C) + (A+B-C)*(-A+B+C)), TRI)
chk("o5 also for all positive reals", lambda A, B, C: np.sqrt(A*B*C)*(np.sqrt(A)+np.sqrt(B)+np.sqrt(C)) - ((-A+B+C)*(A-B+C) + (A-B+C)*(A+B-C) + (A+B-C)*(-A+B+C)), POS)
ident("o5 LHS = 2q - sum a^2", sp.expand((-a+b+c)*(a-b+c) + (a-b+c)*(a+b-c) + (a+b-c)*(-a+b+c) - (2*(a*b+b*c+c*a) - a*a-b*b-c*c)))
ident("o5 Heron factorisation", sp.expand(2*(x**2*y**2+y**2*z**2+z**2*x**2) - x**4-y**4-z**4 - (x+y+z)*(-x+y+z)*(x-y+z)*(x+y-z)))
# o6 Greece 2007
g6 = lambda A, B, C: (C+A-B)**4/(A*(A+B-C)) + (A+B-C)**4/(B*(B+C-A)) + (B+C-A)**4/(C*(C+A-B)) - (A*B+B*C+C*A)
chk("o6 Greece2007", g6, TRI)
ident("o6 Ravi first term", sp.simplify(rv((c+a-b)**4/(a*(a+b-c))) - 8*y**4/(z*(y+z))))
ident("o6 RHS", rv(a*b+b*c+c*a) - ((x+y+z)**2 + (x*y+y*z+z*x)))
chk("o6 final step", lambda p, q, r: 8*(p*p+q*q+r*r)**2 - ((p*p+q*q+r*r) + (p*q+q*r+r*p))*((p*p+q*q+r*r) + 3*(p*q+q*r+r*p)), POS)
close("o6 equality", g6(2.0, 2.0, 2.0), 0)
# o7 INMO 2003: sides a+b/2, b+c/2, c+a/2, area >= 9/4 area
def heron(A, B, C):
    s_ = (A+B+C)/2; return np.sqrt(np.maximum(s_*(s_-A)*(s_-B)*(s_-C), 0))
chk("o7 new triangle exists", lambda A, B, C: np.minimum.reduce([(A+B/2)+(B+C/2)-(C+A/2), (B+C/2)+(C+A/2)-(A+B/2), (C+A/2)+(A+B/2)-(B+C/2)]), TRI)
chk("o7 area >= 9/4 S", lambda A, B, C: heron(A+B/2, B+C/2, C+A/2) - 2.25*heron(A, B, C), TRI)
ident("o7 Ravi -x+y+z = 2x+y", rv((-(a+b/2) + (b+c/2) + (c+a/2))) - (2*x + y))
chk("o7 AM-GM", lambda p, q, r: (2*p+q)*(2*q+r)*(2*r+p) - 27*p*q*r, POS)
close("o7 equilateral ratio", heron(1.5, 1.5, 1.5)/heron(1.0, 1.0, 1.0), 2.25)
# o8 Korea 2009: AB >= 9
def AB8(A, B, C):
    AA = (A*A+B*C)/(B+C) + (B*B+C*A)/(C+A) + (C*C+A*B)/(A+B)
    BB = 1/np.sqrt((A+B-C)*(B+C-A)) + 1/np.sqrt((B+C-A)*(C+A-B)) + 1/np.sqrt((C+A-B)*(A+B-C))
    return AA*BB
chk("o8 Korea2009", lambda A, B, C: AB8(A, B, C) - 9, TRI)
chk("o8 A >= a+b+c (all positive)", lambda A, B, C: (A*A+B*C)/(B+C) + (B*B+C*A)/(C+A) + (C*C+A*B)/(A+B) - (A+B+C), POS)
ident("o8 A - sum a", sp.simplify((a*a+b*c)/(b+c) - a - (a-b)*(a-c)/(b+c)))
close("o8 equality", AB8(1.0, 1.0, 1.0), 9)
# o9 ISL 2006 A5
def isl06(A, B, C):
    sa, sb, sc = np.sqrt(A), np.sqrt(B), np.sqrt(C)
    return np.sqrt(B+C-A)/(sb+sc-sa) + np.sqrt(C+A-B)/(sc+sa-sb) + np.sqrt(A+B-C)/(sa+sb-sc)
chk("o9 ISL2006A5", lambda A, B, C: 3 - isl06(A, B, C), TRI)
X9, Y9, Z9 = sp.symbols('X Y Z', positive=True)
ident("o9 q^2+r^2-p^2", sp.expand((((Z9+X9)/2)**2 + ((X9+Y9)/2)**2 - ((Y9+Z9)/2)**2) - (X9**2 - (X9-Y9)*(X9-Z9)/2)))
chk("o9 Schur t=-2", lambda p, q, r: (p-q)*(p-r)/p**2 + (q-r)*(q-p)/q**2 + (r-p)*(r-q)/r**2, POS)
chk("o9 sqrt(1+2u) <= 1+u", lambda s: 1 + s - np.sqrt(1 + 2*s), rng.uniform(-0.5, 50, (N, 1)))

finish()
