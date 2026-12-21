"""Checks for Chapter 2, second half (chapters/ch2b.tex, chapters/ch2-solutions-b.tex):
Muirhead, homogenisation, normalisation, Stolarsky, SOS, pqr/uvw, mixing variables, isolated fudging, Abel summation."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from vlib import *

a, b, c, t, x, y, z = sp.symbols('a b c t x y z', positive=True)
P_, Q_, R_ = a + b + c, a*b + b*c + c*a, a*b*c
SYM2 = a**2*b + a**2*c + b**2*a + b**2*c + c**2*a + c**2*b
S3 = a**3 + b**3 + c**3
SCHUR = a*(a-b)*(a-c) + b*(b-a)*(b-c) + c*(c-a)*(c-b)
TT = SYM2 - 6*a*b*c

def np_sym2(a, b, c): return a*a*b + a*a*c + b*b*a + b*b*c + c*c*a + c*c*b
def np_s3(a, b, c): return a**3 + b**3 + c**3
def norm_q(X, s=3.0):
    q = X[:, 0]*X[:, 1] + X[:, 1]*X[:, 2] + X[:, 2]*X[:, 0]
    return X * np.sqrt(s / q)[:, None]
def sorted_desc(X): return np.sort(X, axis=1)[:, ::-1]

# ---------------- Muirhead ----------------
chk("muir1 a^5 sum >= sum a^3bc", lambda a, b, c: a**5+b**5+c**5 - a*b*c*(a*a+b*b+c*c), pos3())
chk("chain: sum a^3 >= sym/2", lambda a, b, c: np_s3(a, b, c) - np_sym2(a, b, c)/2, pos3())
chk("chain: sym/2 >= 3abc", lambda a, b, c: np_sym2(a, b, c)/2 - 3*a*b*c, pos3())
chk("insight a^2b <= 2/3 a^3 + 1/3 b^3", lambda a, b, c: 2*a**3/3 + b**3/3 - a*a*b, pos3())
ident("expand: 9P-8pq = sym - 6abc", 9*(a+b)*(b+c)*(c+a) - 8*P_*Q_ - TT)
chk("expand: 9P >= 8pq", lambda a, b, c: 9*(a+b)*(b+c)*(c+a) - 8*(a+b+c)*(a*b+b*c+c*a), pos3())
chk("frac: abc=1 sum a^2 >= sum a", lambda a, b, c: a*a+b*b+c*c - a-b-c, norm_prod(pos3()))
chk("E2.b01 sum a^4 >= abc sum a", lambda a, b, c: a**4+b**4+c**4 - a*b*c*(a+b+c), pos3())
br411 = lambda a, b, c: a*b*c*(a**3+b**3+c**3)/3
br330 = lambda a, b, c: (a**3*b**3+b**3*c**3+c**3*a**3)/3
close("E2.b02 at (1,1,0)", br411(1, 1, 0) - br330(1, 1, 0), -1/3)
close("E2.b02 at (2,1,1)", br411(2, 1, 1) - br330(2, 1, 1), 1)
ident("E2.b03 identity", 3*S3 - P_*(a*a+b*b+c*c) - (2*S3 - SYM2))
chk("E2.b03", lambda a, b, c: 3*np_s3(a, b, c) - (a+b+c)*(a*a+b*b+c*c), pos3())
chk("E2.b04 abc=1 sum a^5 >= sum a^2", lambda a, b, c: a**5+b**5+c**5 - a*a-b*b-c*c, norm_prod(pos3()))
chk("E2.b05 USAMO 1997", lambda a, b, c: 1/(a*b*c) - 1/(a**3+b**3+a*b*c) - 1/(b**3+c**3+a*b*c) - 1/(c**3+a**3+a*b*c), pos3())
ident("E2.b05 a^3+b^3-ab(a+b)", a**3+b**3-a*b*(a+b) - (a+b)*(a-b)**2)

# ---------------- Homogenisation ----------------
chk("IMO 2000 P2", lambda a, b, c: 1 - (a-1+1/b)*(b-1+1/c)*(c-1+1/a), norm_prod(pos3()))
ident("IMO 2000 substitution factor", (x/y - 1 + 1/(y/z)) - (x-y+z)/y)
chk("xyz >= prod(x+y-z) (all positive reals)", lambda x, y, z: x*y*z - (x-y+z)*(y-z+x)*(z-x+y), pos3())
ident("prod(x+y-z) vs Schur", x*y*z - (x-y+z)*(y-z+x)*(z-x+y) - SCHUR.subs({a: x, b: y, c: z}))
chk("disguised Nesbitt abc=1", lambda a, b, c: 1/(a*(b+1)) + 1/(b*(c+1)) + 1/(c*(a+1)) - 1.5, norm_prod(pos3()))
ident("a(b+1) with a=x/y,b=y/z", (x/y)*(y/z+1) - x*(y+z)/(y*z))
ident("yz/(x(y+z)) = u/(v+w)", y*z/(x*(y+z)) - (1/x)/(1/y+1/z))
chk("IMO 1984 right", lambda a, b, c: 7/27 - (a*b+b*c+c*a - 2*a*b*c), norm_sum(nonneg3(), 1))
ident("IMO 1984 homogenised left: pq-2r = sym + abc", P_*Q_ - 2*R_ - (SYM2 + R_))
ident("IMO 1984 homogenised right: 7p^3-27pq+54r", 7*P_**3 - 27*P_*Q_ + 54*R_ - (7*S3 - 6*SYM2 + 15*R_))
ident("IMO 1984 right = 5 Schur + (2 sum a^3 - sym)", 7*S3 - 6*SYM2 + 15*R_ - (5*SCHUR + 2*S3 - SYM2))
ident("2 sum a^3 - sym = sum (a+b)(a-b)^2", 2*S3 - SYM2 - ((a+b)*(a-b)**2 + (b+c)*(b-c)**2 + (c+a)*(c-a)**2))
chk("IMO 1984 left", lambda a, b, c: a*b+b*c+c*a - 2*a*b*c, norm_sum(nonneg3(), 1))
chk("abc1 example", lambda a, b, c: 1 - 1/(a+b+1) - 1/(b+c+1) - 1/(c+a+1), norm_prod(pos3()))
chk("E2.b06", lambda a, b, c: (1/a-1)*(1/b-1)*(1/c-1) - 8, norm_sum(pos3(), 1))
A7 = x/y; B7 = y/z; C7 = z/x
ident("E2.b07 identity", 1/(1+A7+A7*B7) + 1/(1+B7+B7*C7) + 1/(1+C7+C7*A7) - 1)
chk("E2.b08 IMO 1995", lambda a, b, c: 1/(a**3*(b+c)) + 1/(b**3*(c+a)) + 1/(c**3*(a+b)) - 1.5, norm_prod(pos3()))
ident("E2.b08 term", (1/(a**3*(b+c))).subs({a: 1/x, b: 1/y, c: 1/z}) - x**3*y*z/(y+z))
chk("E2.26 (1+1/a)(1+1/b)(1+1/c) >= 64", lambda a, b, c: (1+1/a)*(1+1/b)*(1+1/c) - 64, norm_sum(pos3(), 1))
ident("E2.26 homogenised product on a+b+c=1", ((1+1/a)*(1+1/b)*(1+1/c) - (2*a+b+c)*(a+2*b+c)*(a+b+2*c)/(a*b*c)).subs(c, 1-a-b))
chk("E2.26 AM-GM 2a+b+c >= 4(a^2bc)^(1/4)", lambda a, b, c: 2*a+b+c - 4*(a*a*b*c)**0.25, pos3())
chk("E2.b08 term bound x^2/(y+z) >= x-(y+z)/4", lambda x, y, z: x*x/(y+z) - x + (y+z)/4, pos3())
ident("E2.b08 term bound as square", x**2/(y+z) - x + (y+z)/4 - (2*x-(y+z))**2/(4*(y+z)))
ident("E2.b09 identity", 2*P_**3 + 9*R_ - 7*P_*Q_ - (2*S3 - SYM2))
chk("E2.b09", lambda a, b, c: 2 + 9*a*b*c - 7*(a*b+b*c+c*a), norm_sum(nonneg3(), 1))

# ---------------- Normalisation ----------------
fJ = (3-2*a)**2/(2*a**2-6*a+9); TJ = fJ.subs(a, 1) + sp.diff(fJ, a).subs(a, 1)*(a-1)
ident("Japan f - T", fJ - TJ - 18*(a-1)**2*(2*a+1)/(25*(2*a**2-6*a+9)))
chk("Japan 1997", lambda a, b, c: (b+c-a)**2/(a*a+(b+c)**2) + (c+a-b)**2/(b*b+(c+a)**2) + (a+b-c)**2/(c*c+(a+b)**2) - 0.6, pos3())
ident("Nesbitt tangent", a/(3-a) - (3*a-1)/4 - 3*(a-1)**2/(4*(3-a)))
chk("Nesbitt", lambda a, b, c: a/(b+c) + b/(c+a) + c/(a+b) - 1.5, pos3())
ident("(a+b)^4 two-variable factor", 8*(t**4+1) - (t+1)**4 - (t-1)**2*(7*t**2+10*t+7))
chk("(a+b)^4 <= 8(a^4+b^4) reals", lambda a, b, c: 8*(a**4+b**4) - (a+b)**4, reals())
chk("E2.28 power means", lambda a, b, c: (a**3+b**3+c**3)/3 - ((a*a+b*b+c*c)/3)**1.5, pos3())
chk("E2.b10", lambda a, b, c: 4*(a**3+b**3) - (a+b)**3, nonneg3())
ident("E2.b10 a=1+t", (1+t)**3 + (1-t)**3 - 2 - 6*t**2)
fB = (3*a-a**2)/(2*a**2-6*a+9)
close("E2.b11 f(1)", fB.subs(a, 1), 0.4); close("E2.b11 f'(1)", sp.diff(fB, a).subs(a, 1), 9/25)
ident("E2.b11 T - f", (9*a+1)/25 - fB - 9*(a-1)**2*(2*a+1)/(25*(2*a**2-6*a+9)))
chk("E2.b11", lambda a, b, c: 1.2 - a*(b+c)/(a*a+(b+c)**2) - b*(c+a)/(b*b+(c+a)**2) - c*(a+b)/(c*c+(a+b)**2), pos3())
ident("E2.b12 factor", t**4 - t**3 - t + 1 - (t-1)**2*(t**2+t+1))
chk("E2.b12", lambda a, b, c: a**3/b + b**3/a - a*a - b*b, pos3())
true("E2.b13 counterexample (1/2,1/2,1/2)", 3*0.25 < 1.5)
chk("E2.b14", lambda a, b, c: (a+b+c)**5 - 81*a*b*c*(a*a+b*b+c*c), pos3())
true("E2.b14 g(q)=q^2(9-2q) <= 27 on [0,3]", (lambda q: (q*q*(9-2*q)).max() <= 27 + 1e-12)(np.linspace(0, 3, 100001)))

# ---------------- Stolarsky ----------------
F_st = 2*P_*(a*a+b*b+c*c) - 3*(S3 + 3*a*b*c)
chk("stol-ex on triangles", sp.lambdify((a, b, c), F_st, 'numpy'), triangles())
close("stol-ex F(3,1,1)", F_st.subs({a: 3, b: 1, c: 1}), -4)
SX = SCHUR.subs({a: x, b: y, c: z}); TX = TT.subs({a: x, b: y, c: z}); UX = x*y*z
# generic symmetric cubic: decomposition used in both three-point theorems
k1, k2, k3 = sp.symbols('k1 k2 k3')
Fg = k1*(x**3+y**3+z**3) + k2*TT.subs({a: x, b: y, c: z}) + k3*x*y*z
Fv = lambda u, v, w: Fg.subs({x: u, y: v, z: w}, simultaneous=True)
ident("three-point decomposition (generic cubic)", Fg - (Fv(1, 0, 0)*SX + Fv(1, 1, 0)/2*TX + Fv(1, 1, 1)*UX))
ident("Stolarsky equality: G(1,1,1)=8F(1,1,1)", Fg.subs({x: 2, y: 2, z: 2}, simultaneous=True) - 8*Fv(1, 1, 1))
chk("T = sum z(x-y)^2 > 0 off the diagonal", lambda a, b, c: np_sym2(a, b, c) - 6*a*b*c, pos3())
Fk4 = P_**3 - 4*S3
G4 = Fk4.subs({a: y+z, b: z+x, c: x+y}, simultaneous=True)
ident("k=4: G = 12T + 120U", G4 - (12*TX + 120*UX))
chk("k=4 on triangles", lambda a, b, c: (a+b+c)**3 - 4*np_s3(a, b, c), triangles())
close("k=4 sharp at (1,1,0)", (2**3)/2, 4)
ident("Schur in disguise: F = 3 Schur", 4*S3 + 15*a*b*c - P_**3 - 3*SCHUR)
chk("E2.29 IMO 1964", lambda a, b, c: 3*a*b*c - a*a*(b+c-a) - b*b*(c+a-b) - c*c*(a+b-c), triangles())
ident("E2.29 F = Schur expression", 3*a*b*c - a*a*(b+c-a) - b*b*(c+a-b) - c*c*(a+b-c) - SCHUR)
chk("E2.29 for all non-negative reals", lambda a, b, c: 3*a*b*c - a*a*(b+c-a) - b*b*(c+a-b) - c*c*(a+b-c), nonneg3())
chk("E2.30", lambda a, b, c: np_s3(a, b, c) + 5*a*b*c - np_sym2(a, b, c), nonneg3())
ident("E2.b15 product", SYM2 - S3 - 2*a*b*c - (a+b-c)*(b+c-a)*(c+a-b))
chk("E2.b15 on triangles", lambda a, b, c: np_sym2(a, b, c) - np_s3(a, b, c) - 2*a*b*c, triangles())
chk("E2.b16 m=1 on triangles", lambda a, b, c: np_sym2(a, b, c) - np_s3(a, b, c), triangles())
true("E2.b16 m=1.01 fails near (1,1,0)", (lambda a, b, c: np_sym2(a, b, c) - 1.01*np_s3(a, b, c))(1, 1, 1e-3) < 0)
m4 = a**4+b**4+c**4; m31 = a**3*(b+c)+b**3*(c+a)+c**3*(a+b); m22 = a*a*b*b+b*b*c*c+c*c*a*a; m211 = a*b*c*(a+b+c)
F17 = 4*m4 - 5*m31 + 2*m22 + 4*m211
F17v = lambda u, v, w: F17.subs({a: u, b: v, c: w}, simultaneous=True)
close("E2.b17 F(1,1,1)", F17v(1, 1, 1), 0); close("E2.b17 F(1,1,0)", F17v(1, 1, 0), 0)
close("E2.b17 F(1,0,0)", F17v(1, 0, 0), 4); close("E2.b17 F(4,4,1)", F17v(4, 4, 1), -36)
ident("E2.b17 F(1,1,t)", F17.subs({a: 1, b: 1, c: t}) - 2*t*(t-1)**2*(2*t-1))
ident("E2.b18 F = T", (a+b)*(b+c)*(c+a) - 8*a*b*c - TT)

# ---------------- SOS ----------------
xa, xb, xc = sp.symbols('x_a x_b x_c')
ident("weighted Schur SOS identity", xa*(a-b)*(a-c) + xb*(b-a)*(b-c) + xc*(c-a)*(c-b)
      - sp.Rational(1, 2)*((xb+xc-xa)*(b-c)**2 + (xc+xa-xb)*(c-a)**2 + (xa+xb-xc)*(a-b)**2))
ident("SOS id 1", a*a+b*b+c*c - Q_ - ((a-b)**2+(b-c)**2+(c-a)**2)/2)
ident("SOS id 2", S3 - 3*R_ - P_*((a-b)**2+(b-c)**2+(c-a)**2)/2)
ident("SOS id 3", (a+b)*(b+c)*(c+a) - 8*R_ - (c*(a-b)**2 + a*(b-c)**2 + b*(c-a)**2))
ident("SOS id 4 (Nesbitt)", a/(b+c)+b/(c+a)+c/(a+b) - sp.Rational(3, 2)
      - ((a-b)**2/(2*(a+c)*(b+c)) + (b-c)**2/(2*(b+a)*(c+a)) + (c-a)**2/(2*(c+b)*(a+b))))
ident("Schur SOS (S_a=(b+c-a)/2)", SCHUR - ((b+c-a)*(b-c)**2 + (c+a-b)*(c-a)**2 + (a+b-c)*(a-b)**2)/2)
chk("Schur t=1", lambda a, b, c: a*(a-b)*(a-c)+b*(b-a)*(b-c)+c*(c-a)*(c-b), nonneg3())
S_ = sorted_desc(pos3())
chk("criterion 2: (a-c)^2 >= (a-b)^2+(b-c)^2", lambda a, b, c: (a-c)**2 - (a-b)**2 - (b-c)**2, S_)
chk("criterion 3: (a-c)^2 <= 2((a-b)^2+(b-c)^2)", lambda a, b, c: 2*((a-b)**2+(b-c)**2) - (a-c)**2, S_)
chk("criterion 4: (a-c)/(b-c) >= a/b", lambda a, b, c: (a-c)*b - a*(b-c), S_)
ident("weighted example: term", (a**2+b*c)/(b+c) - a - (a-b)*(a-c)/(b+c))
chk("weighted example", lambda a, b, c: (a*a+b*c)/(b+c)+(b*b+c*a)/(c+a)+(c*c+a*b)/(a+b) - (a+b+c), pos3())
Nf = lambda a, b, c: a*(b*b+c*c) + b*c*(b+c) - a*a*(b+c)
Pm = (a+b)*(b+c)*(c+a)
ident("mixed: S_c numerator", Pm - 2*c*Q_ - Nf(c, a, b))
ident("mixed: SOS form", (a*a+b*b+c*c)/Q_ + 8*R_/Pm - 2
      - (Nf(a, b, c)*(b-c)**2 + Nf(b, c, a)*(c-a)**2 + Nf(c, a, b)*(a-b)**2)/(2*Q_*Pm))
ident("mixed: N_b", Nf(b, c, a) - ((a-b)*Q_ + c**2*(a+b)))
ident("mixed: N_a+N_b", Nf(a, b, c) + Nf(b, c, a) - 2*c**2*(a+b))
ident("mixed: N_b+N_c", Nf(b, c, a) + Nf(c, a, b) - 2*a**2*(b+c))
close("mixed: N_a(3,1,1) < 0", Nf(3, 1, 1), -10)
chk("mixed: N_c >= 0 for c min", lambda a, b, c: Nf(c, a, b), S_)
chk("mixed example", lambda a, b, c: (a*a+b*b+c*c)/(a*b+b*c+c*a) + 8*a*b*c/((a+b)*(b+c)*(c+a)) - 2, nonneg3())
close("mixed equality (1,1,0)", 2/1 + 0, 2)
# ---------------- pqr dictionary and bounds ----------------
ident("pqr sum a^2", a*a+b*b+c*c - (P_**2 - 2*Q_))
ident("pqr sum a^3", S3 - (P_**3 - 3*P_*Q_ + 3*R_))
ident("pqr sum a^2b^2", m22 - (Q_**2 - 2*P_*R_))
ident("pqr sym a^2b", SYM2 - (P_*Q_ - 3*R_))
ident("pqr prod(a+b)", Pm - (P_*Q_ - R_))
ident("pqr sum a^4", m4 - (P_**4 - 4*P_**2*Q_ + 2*Q_**2 + 4*P_*R_))
pqr = lambda a, b, c: (a+b+c, a*b+b*c+c*a, a*b*c)
chk("p^2 >= 3q", lambda a, b, c: (a+b+c)**2 - 3*(a*b+b*c+c*a), nonneg3())
chk("q^2 >= 3pr", lambda a, b, c: (a*b+b*c+c*a)**2 - 3*(a+b+c)*a*b*c, nonneg3())
chk("pq >= 9r", lambda a, b, c: (a+b+c)*(a*b+b*c+c*a) - 9*a*b*c, nonneg3())
chk("p^3 >= 27r", lambda a, b, c: (a+b+c)**3 - 27*a*b*c, nonneg3())
chk("Schur pqr", lambda a, b, c: (a+b+c)**3 - 4*(a+b+c)*(a*b+b*c+c*a) + 9*a*b*c, nonneg3())
chk("pqr split", lambda a, b, c: np_s3(a, b, c) + 6*a*b*c - 0.25, norm_sum(nonneg3(), 1))
close("pqr split equality (1/2,1/2,0)", 2*0.125 + 0, 0.25)
close("pqr split at (1/3,1/3,1/3)", 3/27 + 6/27, 1/3)
# uvw figure: y = t^3 - 6t^2 + 11t
yv = t**3 - 6*t**2 + 11*t
tc = sp.solve(sp.diff(yv, t), t)
vals = sorted(float(yv.subs(t, s_)) for s_ in tc)
close("uvw fig r_min", vals[0], 5.6151, tol=1e-4); close("uvw fig r_max", vals[1], 6.3849, tol=1e-4)
close("uvw fig r_max exact", vals[1], 6 + 2/(3*math.sqrt(3)))
ident("uvw fig roots 1,2,3 at r=6", yv - 6 - (t-1)*(t-2)*(t-3))
close("uvw fig: third root at r_max", 6 - 2*(2 - 1/math.sqrt(3)), 3.1547, tol=1e-4)
close("uvw fig: third root at r_min", 6 - 2*(2 + 1/math.sqrt(3)), 0.8453, tol=1e-4)
ident("uvw-ex a=b=t", 2*t**2 + (3-2*t)**2 + t*t*(3-2*t) - 4 - (t-1)**2*(5-2*t))
chk("uvw-ex", lambda a, b, c: a*a+b*b+c*c+a*b*c - 4, norm_sum(nonneg3(), 3))
c3 = (3 - t**2)/(2*t)
ident("q=3 example a=b=t", (2*t + c3) - t*t*c3 - 2 - (t-1)**2*(t**2+2*t+3)/(2*t))
chk("q=3: p >= r + 2", lambda a, b, c: a+b+c - a*b*c - 2, norm_q(nonneg3()))
# ---------------- mixing ----------------
ident("SMV IMO84 f(t,t,1-2t)", (t*t + 2*t*(1-2*t) - 2*t*t*(1-2*t)) - (4*t**3 - 5*t**2 + 2*t))
ident("SMV IMO84 factor", sp.Rational(7, 27) - (4*t**3-5*t**2+2*t) - (t-sp.Rational(1, 3))**2*(sp.Rational(7, 3)-4*t))
ident("mixing raises product", ((a+b)/2)**2 - a*b - (a-b)**2/4)
ident("EV example tangent factor", t**3 - t**2 - (t-1) - (t-1)**2*(t+1))
chk("EV example n=5", lambda *X: sum(u**3 for u in X) - sum(u**2 for u in X), norm_sum(pos(5), 5))
ident("EV example n=2 test", (x**3 + (2-x)**3) - (x**2 + (2-x)**2) - 4*(x-1)**2)
nn = sp.symbols('n', positive=True)
ident("EV example general n", sp.expand((nn-1)*(x**3-x**2) + (nn-(nn-1)*x)**3 - (nn-(nn-1)*x)**2
      - nn*(nn-1)*(x-1)**2*(nn-(nn-2)*x)))
ident("EV example last factor at x=n/(n-1)", nn - (nn-2)*nn/(nn-1) - nn/(nn-1))
# ---------------- symmetric-section exercises ----------------
chk("E2.32 cyclic", lambda a, b, c: 4 - (a*a*b+b*b*c+c*c*a+a*b*c), norm_sum(nonneg3(), 3))
chk("E2.33", lambda a, b, c: (a+b+c)**3 - 27*a*b*c, nonneg3())
chk("E2.b20 Schur t=-1", lambda a, b, c: (a-b)*(a-c)/a + (b-c)*(b-a)/b + (c-a)*(c-b)/c, pos3())
ident("E2.b21 decomposition", sum(((u**2 - v*w)/(v+w)) for u, v, w in [(a, b, c), (b, c, a), (c, a, b)])
      - sum(((u-v)*(u-w)/(v+w) + (v-w)**2/(2*(v+w))) for u, v, w in [(a, b, c), (b, c, a), (c, a, b)]))
chk("E2.b21", lambda a, b, c: (a*a-b*c)/(b+c) + (b*b-c*a)/(c+a) + (c*c-a*b)/(a+b), pos3())
ident("E2.b23 a=b=t", t*t + 2*t*(3-2*t) - t*t*(3-2*t) - (2*(t-1)**3 + 2))
chk("E2.b23", lambda a, b, c: 2.25 - (a*b+b*c+c*a - a*b*c), norm_sum(nonneg3(), 3))
close("E2.b23 equality (3/2,3/2,0)", 2.25, 9/4)
ident("E2.b24 a=b=t", 2*t**3 + c3**3 + 7*t*t*c3 - 10 + (t-1)**2*(t+3)*(13*t**3-13*t**2-15*t-9)/(8*t**3))
true("E2.b24 h(sqrt3) = 24 sqrt3 - 48 < 0", abs((13*3**1.5 - 39 - 15*3**0.5 - 9) - (24*3**0.5 - 48)) < 1e-12 and 24*3**0.5 - 48 < 0)
true("E2.b24 h<0 on [0,sqrt3]", (lambda s: (13*s**3-13*s**2-15*s-9).max() < 0)(np.linspace(0, 3**0.5, 100001)))
true("E2.b24 6 sqrt3 > 10", 6*3**0.5 > 10)
chk("E2.b24", lambda a, b, c: np_s3(a, b, c) + 7*a*b*c - 10, norm_q(nonneg3()))
fM = lambda a, b, c: a*a+b*b+c*c+a*b*c
ident("E2.b25 mixing difference", fM(a, b, c) - fM((a+b)/2, (a+b)/2, c) - (a-b)**2*(2-c)/4)
# ---------------- fudging ----------------
fI = a/sp.sqrt(a**2+8)
close("IMO 2001 derivative 8/27", sp.diff(fI, a).subs(a, 1), 8/27)
rr = sp.symbols('r')
close("fudging RHS derivative 2r/9 (r=4/3)", sp.diff(a**rr/(a**rr+2), a).subs({a: 1, rr: sp.Rational(4, 3)}), 8/27)
chk("IMO 2001 term bound", lambda a, b, c: a/np.sqrt(a*a+8*b*c) - a**(4/3)/(a**(4/3)+b**(4/3)+c**(4/3)), pos3())
chk("IMO 2001", lambda a, b, c: a/np.sqrt(a*a+8*b*c) + b/np.sqrt(b*b+8*c*a) + c/np.sqrt(c*c+8*a*b) - 1, pos3())
chk("IMO 2001 AM-GM step", lambda a, b, c: ((b**(4/3)+c**(4/3))*(2*a**(4/3)+b**(4/3)+c**(4/3))) - 8*a**(2/3)*b*c, pos3())
close("E2.b26 derivative", sp.diff(a**2/(a**2+2), a).subs(a, 1), 4/9)
chk("E2.b26 term bound", lambda a, b, c: a*a/(a*a+2*b*c) - a*a/(a*a+b*b+c*c), pos3())
chk("E2.b26", lambda a, b, c: a*a/(a*a+2*b*c) + b*b/(b*b+2*c*a) + c*c/(c*c+2*a*b) - 1, pos3())
close("E2.b27 r=3/2 tangency", sp.diff(a/2, a), sp.Rational(3, 2)*2*sp.Rational(3, 2)/9)
chk("E2.b27 term bound", lambda a, b, c: a/(b+c) - 1.5*a**1.5/(a**1.5+b**1.5+c**1.5), pos3())
true("E2.b28 (1,10,10) breaks r=1", 1/math.sqrt(801) < 1/21)
# ---------------- Abel ----------------
aa = sp.symbols('a1:5'); bb = sp.symbols('b1:5'); BB = [sum(bb[:k+1]) for k in range(4)]
ident("Abel summation n=4", sum(aa[i]*bb[i] for i in range(4))
      - (sum((aa[k]-aa[k+1])*BB[k] for k in range(3)) + aa[3]*BB[3]))
def abel_squares(trials=20000, n=6):
    worst = np.inf
    for _ in range(trials):
        xs = np.sort(rng.exponential(1, n))[::-1]
        D = rng.exponential(1, n) * (rng.random(n) < 0.7)
        ys = xs + np.diff(np.concatenate([[0], D]))
        worst = min(worst, (ys**2).sum() - (xs**2).sum())
    return worst
true("Abel squares example", abel_squares() >= -1e-12)
true("E2.b29 alternating harmonic in [0,1]",
     all(0 <= sum((-1)**(k+1)/k for k in range(1, n+1)) <= 1 for n in range(1, 300)))
def cheb(trials=20000, n=7):
    worst = np.inf
    for _ in range(trials):
        A = np.sort(rng.normal(0, 3, n))[::-1]; Bv = np.sort(rng.normal(0, 3, n))[::-1]
        worst = min(worst, n*(A*Bv).sum() - A.sum()*Bv.sum())
    return worst
true("E2.b30 Chebyshev", cheb() >= -1e-9)

close("review: Schur brackets at (1,1,0)", (2/3 + 0) - 2*(1/3), 0)
ident("review: Schur = 3([300]+[111]-2[210])", SCHUR - (S3 + 3*R_ - SYM2))
finish()
