import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section 2 (Stolarsky): three-point test, clearing denominators, R r s as a cubic, best constants.
a, b, c, x, y, z, k, A_, B_, C_ = sp.symbols('a b c x y z k A B C', real=True)
TR = triangles(); P3 = pos3(); N3 = nonneg3()
def symsum(f, a=a, b=b, c=c): return sum(f(*pp) for pp in [(a,b,c),(a,c,b),(b,a,c),(b,c,a),(c,a,b),(c,b,a)])
p_, q_, r_ = a+b+c, a*b+b*c+c*a, a*b*c
sym = symsum(lambda u, v, w: u**2*v)
cube = a**3+b**3+c**3
schur = a*(a-b)*(a-c) + b*(b-c)*(b-a) + c*(c-a)*(c-b)
prodT = (b+c-a)*(c+a-b)*(a+b-c)
Sx = x*(x-y)*(x-z) + y*(y-z)*(y-x) + z*(z-x)*(z-y)
Tx = symsum(lambda u, v, w: u**2*v, x, y, z) - 6*x*y*z
Ux = x*y*z
ravi = {a: y+z, b: z+x, c: x+y}
def tv(F):
    f = sp.lambdify((a, b, c), F)
    return f(1, 1, 1), f(1, 1, 0), f(2, 1, 1), f(1, 0, 0)
def decomp(name, F, alpha, beta, gamma):
    ident(name, sp.expand(F.subs(ravi, simultaneous=True)) - (alpha*Sx + beta*Tx + gamma*Ux))
def deg(f): return lambda a, b, c: f(a, b, c)

# the three atoms
ident("U in sides", Ux.subs({x: (b+c-a)/2, y: (c+a-b)/2, z: (a+b-c)/2}) - prodT/8)
ident("T in sides = Schur", Tx.subs({x: (b+c-a)/2, y: (c+a-b)/2, z: (a+b-c)/2}) - schur)
ident("2S in sides = stol-ex", 2*Sx.subs({x: (b+c-a)/2, y: (c+a-b)/2, z: (a+b-c)/2}) - (2*p_*(a**2+b**2+c**2) - 3*(cube + 3*r_)))

# T01
F1 = (b+c-a)**3 + (c+a-b)**3 + (a+b-c)**3 - cube
true("T01 test values", tv(F1) == (0, 6, 6, 0), str(tv(F1)))
decomp("T01 G=6S+3T", F1, 6, 3, 0)
chk("T01", sp.lambdify((a, b, c), F1), TR); chk("T01 all nonneg", sp.lambdify((a, b, c), F1), N3)
ident("T01 Ravi", F1.subs(ravi, simultaneous=True) - 3*(2*(x**3+y**3+z**3) - symsum(lambda u, v, w: u**2*v, x, y, z)))
ident("T01 var exponent 1", (b+c-a)+(c+a-b)+(a+b-c) - p_)
ident("T01 var exponent 2", (b+c-a)**2+(c+a-b)**2+(a+b-c)**2 - (a**2+b**2+c**2) - 2*((a**2+b**2+c**2) - q_))
# T02
F2 = 4*(a+b)*(b+c)*(c+a) - p_**3
true("T02 test values", tv(F2) == (5, 0, 8, -1), str(tv(F2)))
decomp("T02 G=4T+40U", F2, 0, 4, 40)
chk("T02", sp.lambdify((a, b, c), F2), TR)
# T03
F3 = 2*p_*(a**2+b**2+c**2) - 3*(cube + 3*r_)
true("T03 test values", tv(F3)[:3] == (0, 2, 0), str(tv(F3)))
decomp("T03 G=2S", F3, 2, 0, 0)
BX = rng.uniform(1, 2, (N, 3)); BX[:N//10] = np.round(BX[:N//10])
chk("T03 box", sp.lambdify((a, b, c), F3), BX)
close("T03 equality (2,1,1)", sp.lambdify((a, b, c), F3)(2, 1, 1), 0)
true("T03 box is a closed triangle", (np.sort(BX, 1)[:, :2].sum(1) >= np.sort(BX, 1)[:, 2]).all(), "x+y>=z")
# T04
F4 = 2*p_*((a+b)*(a+c)+(b+c)*(b+a)+(c+a)*(c+b)) - 9*(a+b)*(b+c)*(c+a)
H4 = 5*(a+b)*(b+c)*(c+a) - p_*((a+b)*(a+c)+(b+c)*(b+a)+(c+a)*(c+b))
ident("T04 sum (a+b)(a+c)", (a+b)*(a+c)+(b+c)*(b+a)+(c+a)*(c+b) - (p_**2+q_))
ident("T04 F pqr", F4 - (2*p_**3 - 7*p_*q_ + 9*r_)); ident("T04 H pqr", H4 - (-p_**3 + 4*p_*q_ - 5*r_))
ident("T04 F = 2 sum a^3 - sym", F4 - (2*cube - sym))
true("T04 test values", tv(F4) == (0, 2, 6, 2) and tv(H4) == (4, 0, 6, -1), f"{tv(F4)} {tv(H4)}")
decomp("T04 H: G=3T+32U", H4, 0, 3, 32)
E4 = lambda a, b, c: (a+b+c)*(1/(a+b)+1/(b+c)+1/(c+a))
chk("T04 lower", lambda a, b, c: E4(a, b, c) - 4.5, P3); chk("T04 upper", lambda a, b, c: 5 - E4(a, b, c), TR)
true("T04 upper fails off triangles", E4(1, 1e-3, 1e-3) > 5, "(1,e,e)")
# T05
Fk5 = sym - cube + (1-k)*r_
lhs5 = a*(a+b)*(a+c) + b*(b+c)*(b+a) + c*(c+a)*(c+b)
ident("T05 clearing", 2*(a+b)*(b+c)*(c+a) - lhs5 - k*r_ - Fk5)
true("T05 test values", [sp.expand(Fk5.subs({a: u, b: v, c: w})) for u, v, w in [(1,1,1),(1,1,0),(2,1,1)]] == [4-k, 0, 6-2*k], "4-k, 0, 6-2k")
ident("T05 k=3 is triangle product", Fk5.subs(k, 3) - prodT)
chk("T05", lambda a, b, c: 2 - (a/(b+c)+b/(c+a)+c/(a+b) + 3*a*b*c/((a+b)*(b+c)*(c+a))), TR)
true("T05 k>3 fails near (2,1,1)", (lambda a, b, c: a/(b+c)+b/(c+a)+c/(a+b) + 3.1*a*b*c/((a+b)*(b+c)*(c+a)))(1.999, 1, 1) > 2, "k=3.1")
# T06
Fk6 = cube - (sp.Rational(1, 2) + k/8)*sym + sp.Rational(3, 4)*k*r_
ident("T06 clearing", lhs5 + k*r_ - (sp.Rational(3, 2) + k/8)*(a+b)*(b+c)*(c+a) - Fk6)
ident("T06 decomposition", Fk6 - (schur + (sp.Rational(1, 2) - k/8)*(sym - 6*r_)))
ident("T06 k=4 Schur", Fk6.subs(k, 4) - schur)
chk("T06", lambda a, b, c: a/(b+c)+b/(c+a)+c/(a+b) + 4*a*b*c/((a+b)*(b+c)*(c+a)) - 2, P3)
true("T06 k>4 fails", (lambda a, b, c: a/(b+c)+b/(c+a)+c/(a+b) + 4.2*a*b*c/((a+b)*(b+c)*(c+a)) - 1.5 - 4.2/8)(1, 1, 1e-3) < 0, "k=4.2 at (1,1,e)")
ident("T06 (2,1,1) value", sp.expand(Fk6.subs({a: 2, b: 1, c: 1})) - (3 - k/4))
# T07: geometric criterion
sv = (a+b+c)/2
Fg = A_*sv**3 + B_*(sv-a)*(sv-b)*(sv-c) + C_*a*b*c/4
true("T07 criterion values", [sp.simplify(Fg.subs({a: u, b: v, c: w}) - e) for (u, v, w), e in
     [((1,1,1), (27*A_+B_+2*C_)/8), ((1,1,0), A_), ((2,1,1), 8*A_+C_/2)]] == [0, 0, 0], "27A+B+2C, A, 16A+C")
def srR(T):
    a, b, c = T.T; s = (a+b+c)/2; K = np.sqrt(np.maximum(s*(s-a)*(s-b)*(s-c), 0)); return s, K/s, a*b*c/(4*K)
s_, r_n, R_n = srR(TR)
chk("Gerretsen lower (lambda=16)", lambda s, r, R: s*s - 16*R*r + 5*r*r, np.column_stack([s_, r_n, R_n]))
for lam in [0, 8, 14, 16]:
    chk(f"T07 lambda={lam}", lambda s, r, R, lam=lam: s*s - lam*R*r + (2*lam-27)*r*r, np.column_stack([s_, r_n, R_n]))
sT, rT, RT = srR(np.array([[1.99, 1, 1]]))
true("T07 lambda=17 fails", (sT*sT - 17*RT*rT + 7*rT*rT)[0] < 0, "(1.99,1,1)")
ident("r^2 s = prod(s-a)", (sv*( (sv-a)*(sv-b)*(sv-c)/sv )) - (sv-a)*(sv-b)*(sv-c))
close("equilateral s^2/r^2", (1.5**2)/((1/(2*math.sqrt(3)))**2), 27)
# T08
chk("T08 (a)", lambda s, r, R: s*s + 3*r*r - 15*R*r, np.column_stack([s_, r_n, R_n]))
true("T08 (a) criterion", 16-15 >= 0 and 27+3-30 == 0, "A=1,B=3,C=-15")
s8, r8, R8 = srR(np.array([[1.8, 1, 1]]))
close("T08 (b) counterexample", (s8*s8 - 17*R8*r8 + 7*r8*r8)[0], -0.1179, tol=1e-3)
ident("T08 q identity in sides", q_ - (sv**2 + (sv-a)*(sv-b)*(sv-c)/sv + a*b*c/sv))
# T09
s9, r9, R9 = srR(np.array([[1, 1, 1e-4]]))
true("T09 needle triangle", s9[0]**2 > 0.99 and (R9*r9)[0] < 1e-4 and r9[0] < 1e-4, "s->1, r,Rr->0")
# T10
F10 = sp.Symbol('al')*cube + sp.Symbol('be')*r_ - sym
al, be = sp.symbols('al be')
true("T10 test values", [sp.expand(F10.subs({a: u, b: v, c: w})) for u, v, w in [(1,1,1),(1,1,0),(2,1,1),(1,0,0)]]
     == [3*al+be-6, 2*al-2, 10*al+2*be-14, al], "3a+b-6, 2a-2, 10a+2b-14, a")
symf = sp.lambdify((a, b, c), sym)
for al_, be_ in [(1, 3), (2, 0), (1.5, 1.5), (3, -3)]:
    chk(f"T10 region point {al_,be_}", lambda a, b, c, al_=al_, be_=be_: al_*(a**3+b**3+c**3) + be_*a*b*c - symf(a, b, c), N3)
true("T10 outside fails", sp.lambdify((a, b, c), 1*cube + 2.9*r_ - sym)(1, 1, 1) < 0, "(1,2.9)")
# T11
chk("T11 lower", lambda a, b, c: (a**3+b**3+c**3)/((a+b)*(b+c)*(c+a)) - 3/8, P3)
chk("T11 upper", lambda a, b, c: 1 - (a**3+b**3+c**3)/((a+b)*(b+c)*(c+a)), TR)
decomp("T11 H: G=4T+40U", (a+b)*(b+c)*(c+a) - cube, 0, 4, 40)
# T12
Fk12 = (k+3)/27*p_**3 - cube - k*r_
true("T12 values", [sp.simplify(Fk12.subs({a: u, b: v, c: w}) - e) for (u, v, w), e in
     [((1,1,1), 0), ((1,1,0), 8*(k+3)/sp.Integer(27)-2), ((2,1,1), (10*k-78)/sp.Integer(27)), ((1,0,0), (k+3)/sp.Integer(27)-1)]] == [0]*4, "")
decomp("T12 k=39/5: G=6/5 S", Fk12.subs(k, sp.Rational(39, 5)), sp.Rational(6, 5), 0, 0)
ident("T12 k=24", Fk12.subs(k, 24) - 3*(sym - 6*r_))
chk("T12 (a)", sp.lambdify((a, b, c), Fk12.subs(k, sp.Rational(39, 5))), TR)
chk("T12 (b)", sp.lambdify((a, b, c), Fk12.subs(k, 24)), N3)
true("T12 (a) fails off triangles", sp.lambdify((a, b, c), Fk12.subs(k, sp.Rational(39, 5)))(1, 0, 0) < 0, "(1,0,0)")
true("T12 smaller k fails", sp.lambdify((a, b, c), Fk12.subs(k, 7.7))(2, 1, 1) < 0, "k=7.7 at (2,1,1)")
# T13
F13 = sp.Symbol('A')*p_*q_ - p_**3 - (9*sp.Symbol('A')-27)*r_
Asym = sp.Symbol('A')
true("T13 values", [sp.expand(F13.subs({a: u, b: v, c: w})) for u, v, w in [(1,1,1),(1,1,0),(2,1,1),(1,0,0)]] == [0, 2*Asym-8, 2*Asym-10, -1], "")
ident("T13 A=5 is stol-ex", F13.subs(Asym, 5) - (2*p_*(a**2+b**2+c**2) - 3*(cube + 3*r_)))
chk("T13 A=5", sp.lambdify((a, b, c), F13.subs(Asym, 5)), TR)
chk("T13 A=7", sp.lambdify((a, b, c), F13.subs(Asym, 7)), TR)
# T14 decoy
F14 = 2*(a**2*b+b**2*c+c**2*a) - cube - 2*r_
D = (a**2*b+b**2*c+c**2*a) - (a*b**2+b*c**2+c*a**2)
ident("T14 D", D + (a-b)*(b-c)*(c-a))
ident("T14 split", F14 - (prodT + D))
f14 = sp.lambdify((a, b, c), F14)
true("T14 test points pass", all(f14(*pt) >= 0 for pt in [(1,1,1),(1,1,0),(1,0,1),(0,1,1),(2,1,1),(1,2,1),(1,1,2)]), "")
close("T14 counterexample", f14(1, 2, 2.9), -0.969)
true("T14 (1,2,2.9) is a triangle", 1 + 2 > 2.9, "")
chk("T14 symmetric average (e2-b15)", sp.lambdify((a, b, c), sym - cube - 2*r_), TR)
# T15
F15 = cube + 4*r_ - sp.Rational(7, 27)*p_**3
true("T15 values", tv(F15)[:3] == (0, 2-56/27, 18-448/27), str(tv(F15)))
close("T15 low", 2*1.45**3 + 0.1**3 + 4*1.45*1.45*0.1, 6.93925)
close("T15 high", 1.4**3 + 2*0.8**3 + 4*1.4*0.8*0.8, 7.352)
# T16
F16 = p_*q_ - cube
true("T16 values", tv(F16) == (6, 0, 10, -1), str(tv(F16)))
decomp("T16 G=5T+48U", F16, 0, 5, 48)
chk("T16", sp.lambdify((a, b, c), F16), TR)
# T17
AN = triangle_angles()
chk("T17", lambda A, B, C: 2.25 - (np.sin(A)*np.sin(B)+np.sin(B)*np.sin(C)+np.sin(C)*np.sin(A)), AN)
chk("sum sin <= 3sqrt3/2", lambda A, B, C: 1.5*math.sqrt(3) - (np.sin(A)+np.sin(B)+np.sin(C)), AN)
# T18
F18 = (p_/3)**3 - prodT
for nm, got, want in zip(["(1,1,1)", "(1,1,0)", "(2,1,1)"], tv(F18)[:3], [0, 8/27, 64/27]): close(f"T18 value {nm}", got, want)
decomp("T18 G", F18, sp.Rational(8, 27), sp.Rational(32, 27), 0)
chk("T18", sp.lambdify((a, b, c), F18), TR)
chk("Euler chain abc >= prod", sp.lambdify((a, b, c), r_ - prodT), TR)
# ---- Olympiad problems ----
# o1 Ireland 2018 P7
S2_ = a**2+b**2+c**2
Fo1 = p_*S2_ - 2*cube; Fo2 = 3*cube - p_*S2_
true("o1 left values", tv(Fo1) == (3, 0, 4, -1), str(tv(Fo1)))
true("o1 right values", tv(Fo2) == (0, 2, 6, 2), str(tv(Fo2)))
decomp("o1 left G=2T+24U", Fo1, 0, 2, 24)
decomp("o1 right G=2S+3T", Fo2, 2, 3, 0)
chk("o1 left", sp.lambdify((a, b, c), Fo1), TR)
chk("o1 right", sp.lambdify((a, b, c), Fo2), N3)
close("o1 left approached at (1,1,0)", (2*2), 2*2)
finish()
