"""Checks for chapters/arch/c2-known.tex and c2-known-sol.tex."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *

a, b, c, x, y, z, s, t, k, lam = sp.symbols('a b c x y z s t k lambda', positive=True)
P = pos3(); X3 = norm_sum(pos3(), 3); X1 = norm_prod(pos3()); Xs = norm_sq(pos3(), 3)

# T01
chk("T01 sum a^3/(b+c)^2 >= S/4", lambda a, b, c: a**3/(b+c)**2 + b**3/(c+a)**2 + c**3/(a+b)**2 - (a+b+c)/4, P)
chk("T01 AM-GM step", lambda a, b, c: a**3/(b+c)**2 + (b+c)/4 - 3*a/4, P)
close("T01 k=1/8 from equality", (sp.Rational(1, 4)/2), sp.Rational(1, 8))
for m in [2, 3, 4]:
    chk(f"T01 variation m={m}", lambda a, b, c: a**(m+1)/(b+c)**m + b**(m+1)/(c+a)**m + c**(m+1)/(a+b)**m - (a+b+c)/2**m, P)
close("T01 at equality", 3*1/4, 3/4)

# T02
chk("T02", lambda x, y, z: x**3/(y*z) + y**3/(z*x) + z**3/(x*y) - (x+y+z), P)
chk("T02 step", lambda x, y, z: x**3/(y*z) + y + z - 3*x, P)

# T03  abc=1: sum a^3/(b(c+1)) >= 3/2
chk("T03 abc=1", lambda a, b, c: a**3/(b*(c+1)) + b**3/(c*(a+1)) + c**3/(a*(b+1)) - 1.5, X1)
chk("T03 AM-GM step", lambda a, b, c: a**3/(b*(c+1)) + b/2 + (c+1)/4 - 1.5*a, P)
pp = sp.symbols('pp'); ident("T03 sum of added terms", sp.Rational(3,2)*pp - pp/2 - (pp+3)/4 - (3*pp-3)/4)
close("T03 equality", 3*(1/2), 1.5)

# T04
chk("T04 nested means", lambda a, b, c: 4/3*(a+b+c) - a - np.sqrt(a*b) - np.cbrt(a*b*c), np.vstack([P, nonneg3()]))
L = sp.symbols('L', positive=True)
true("T04 lambda=4 solves b=c", sp.solve(sp.Eq(sp.sqrt(L)/2 + sp.Rational(1, 3), L/3), L) == [4])
close("T04 coef a", 1 + sp.Rational(1, 4) + sp.Rational(1, 12), 4/3)
close("T04 equality (16,4,1)", 16 + 8 + 4, 4/3*21)
chk("T04 variation a+sqrt(ab)", lambda a, b, c: (1+math.sqrt(2))/2*(a+b) - a - np.sqrt(a*b), P)
close("T04 variation equality a=lambda b", (1+math.sqrt(2))**2 + (1+math.sqrt(2)), (1+math.sqrt(2))/2*((1+math.sqrt(2))**2+1))

# T05
U = rng.uniform(1e-6, 1-1e-6, N)
true("T05 min 3+2sqrt2", (2/U + 1/(1-U)).min() >= 3 + 2*math.sqrt(2) - 1e-9)
close("T05 value at a=2-sqrt2", 2/(2-math.sqrt(2)) + 1/(math.sqrt(2)-1), 3 + 2*math.sqrt(2))
ident("T05 expansion", (2/a + 1/b)*(a+b) - (3 + 2*b/a + a/b))

# T06
R = reals(3)
q = R[:, 0]*R[:, 1] + R[:, 1]*R[:, 2] + R[:, 2]*R[:, 0]
R = R[q > 1e-3] / np.sqrt(q[q > 1e-3])[:, None]
chk("T06 10x^2+10y^2+z^2>=4 (reals, q=1)", lambda x, y, z: 10*x*x + 10*y*y + z*z - 4, R)
ident("T06 sum of three", (2*x**2+2*y**2-4*x*y) + (8*x**2+z**2/2-4*x*z) + (8*y**2+z**2/2-4*y*z) - (10*x**2+10*y**2+z**2-4*(x*y+y*z+z*x)))
true("T06 alpha", sp.solve(2*L**2 + L - 10, L) == [2])
close("T06 equality value", (10+10+16)/9, 4); close("T06 constraint", 1/9 + 4/9 + 4/9, 1)

# T07
N3 = nonneg3()
chk("T07", lambda a, b, c: 2*(a*a+b*b+c*c) + a*b*c + 8 - 5*(a+b+c), N3)
ident("T07 after sign trick", (s**2 + s*(c-5) + 2*c**2 - 6*c + 8) - ((s + (c-5)/2)**2 + sp.Rational(7, 4)*(c-1)**2))
a_, b_, c_ = sp.symbols('a_ b_ c_', real=True)
ident("T07 reduction", (2*(a_**2+b_**2+c_**2) + (a_*c_+b_*c_-c_) + 8 - 5*(a_+b_+c_)) - ((a_+b_)**2 + (a_+b_)*(c_-5) + 2*c_**2 - 6*c_ + 8) - (a_-b_)**2)
true("T07 reals fail", 2*300 - 1000 + 8 == -392 and -392 < 50)

# T08
chk("T08", lambda a, b, c: a*a+b*b+c*c + 2*a*b*c + 3 - (1+a)*(1+b)*(1+c), N3)
ident("T08 reduction", (a_**2+b_**2+c_**2 + (a_*c_+b_*c_-c_) + 2 - (a_+b_+c_) - (a_*b_+b_*c_+c_*a_)) - ((c_-1)**2 + ((a_-b_)**2 + (a_-1)**2 + (b_-1)**2)/2))
ident("T08 expansion", (1+a)*(1+b)*(1+c) - (1 + (a+b+c) + (a*b+b*c+c*a) + a*b*c))

# T09
chk("T09 xyz=1", lambda x, y, z: x*x+y*y+z*z + x+y+z - 2*(x*y+y*z+z*x), X1)
ident("T09 factor", t**5 - t**3 - 2*t + 2 - (t-1)**2*(t**3 + 2*t**2 + 2*t + 2))

# T10
for nn in [2, 3, 5]:
    W = rng.dirichlet(np.ones(nn), N//4)
    chk(f"T10 n={nn}", lambda *c: (lambda W: np.exp(np.log(1+1/W).sum(1)) / (nn+1)**nn - 1)(np.column_stack(c)), W)
    chk(f"T10 variation (1/x-1) n={nn}", lambda *c: (lambda W: np.exp(np.log(1/W-1).sum(1)) / max(nn-1, 1)**nn - 1)(np.column_stack(c)), W) if nn > 2 else None
    W5 = W*2.5
    chk(f"T10 variation sum=s n={nn}", lambda *c: (lambda W: np.prod(1+1/W, 1) - (1+nn/2.5)**nn)(np.column_stack(c)), W5)
true("T10 tempting n=2 gives 8<9", 4/math.sqrt(0.25) == 8)

# T11
Y = pos3(); Y = Y * (rng.uniform(0.01, 1.5, (N, 1)) / Y.sum(1, keepdims=True))
chk("T11 S<=3/2", lambda a, b, c: a+b+c + 1/a+1/b+1/c - 7.5, Y)
close("T11 equality", 1.5 + 6, 7.5)

# T12
Z = norm_sq(pos3(), 1)
chk("T12", lambda a, b, c: a/(1-a*a) + b/(1-b*b) + c/(1-c*c) - 3*math.sqrt(3)/2, Z[(Z < 0.999999).all(1)])
chk("T12 a(1-a^2)<=2/(3sqrt3)", lambda a: 2/(3*math.sqrt(3)) - a*(1-a*a), rng.uniform(0, 1, (N, 1)))
close("T12 equality", 3*(1/math.sqrt(3))/(2/3), 3*math.sqrt(3)/2)

# T13  four variables, sum 4: sum a/(1+b^2) >= 2
X4 = norm_sum(pos(4), 4)
f13 = lambda a, b, c, d: a/(1+b*b) + b/(1+c*c) + c/(1+d*d) + d/(1+a*a) - 2
chk("T13 four variables", f13, X4)
chk("T13 step", lambda a, b: a/(1+b*b) - (a - a*b/2), pos(2))
d_ = sp.symbols('d_', positive=True)
ident("T13 leftover factors", a*b+b*c+c*d_+d_*a - (a+c)*(b+d_))
chk("T13 (a+c)(b+d)<=4", lambda a, b, c, d: 4-(a+c)*(b+d), X4)
close("T13 equality", f13(1,1,1,1), 0)
close("T13 n=5 leftover at (5/2,5/2,0,0,0)", 2.5*2.5, 25/4)
true("T13 n=5 method bound below centre value", 5-25/8 < 5/2)
close("T13 n=5 centre value", 5*(1/2), 2.5)

# T14  sum 1/(1+2a^2) >= 1 under a+b+c=3
chk("T14 sum >= 1", lambda a, b, c: 1/(1+2*a*a) + 1/(1+2*b*b) + 1/(1+2*c*c) - 1, X3)
ident("T14 tangent line", 1/(1+2*a**2) - (7-4*a)/9 - 2*(a-1)**2*(4*a+1)/(9*(1+2*a**2)))
true("T14 subtraction bound too weak", 3-3/math.sqrt(2) < 1)
ident("T14 no AM-GM tight at 1", 1+2*a**2-3*a - (2*a-1)*(a-1))
true("T14 1+2a^2-3a<0 at a=3/4", 1+2*0.5625-2.25 < 0)
close("T14 equality", 3/(1+2), 1)

# T15
chk("T15", lambda a, b, c: a/(1+b*c) + b/(1+c*a) + c/(1+a*b) - 1.5, X3)
chk("T15 step", lambda a, b, c: a/(1+b*c) - (a - a*(b+c)/4), P)

# T16
xs = np.exp(rng.uniform(-8, 8, N))
v = (xs*xs+1)/xs + xs/(xs*xs+1)
true("T16 min 5/2", v.min() >= 2.5 - 1e-12, f"min={v.min():.6f}")
close("T16 at x=1", 2 + 0.5, 2.5)
chk("T16 split", lambda t: t/4 + 1/t - 1, np.exp(rng.uniform(-9, 9, (N, 1))))

# T17
chk("T17", lambda a, b, c: a*a/(b+2*c) + b*b/(c+2*a) + c*c/(a+2*b) - (a+b+c)/3, P)
M = sp.Matrix([[-3, 1, 2], [2, -3, 1], [1, 2, -3]])
true("T17 linear system rank 2, kernel (1,1,1)", M.rank() == 2 and (M*sp.Matrix([1, 1, 1])).is_zero_matrix)

# T18
R = reals(3); R = R / np.sqrt((R**2).sum(1, keepdims=True))
chk("T18 xy+yz<=sqrt2/2", lambda x, y, z: math.sqrt(2)/2 - (x*y + y*z), R)
close("T18 equality", 0.5*math.sqrt(2)/2*2, math.sqrt(2)/2)
close("T18 on sphere", 0.25 + 0.5 + 0.25, 1)
ident("T18 squares", (x - y/sp.sqrt(2))**2 - (x**2 + y**2/2 - sp.sqrt(2)*x*y))

# T19
chk("T19", lambda a, b, c: a*a/(a+2*b*b) + b*b/(b+2*c*c) + c*c/(c+2*a*a) - 1, X3)
chk("T19 step", lambda a, b, c: a*a/(a+2*b*b) - (a - 2/3*(a*b)**(2/3)), P)
chk("T19 (ab)^(2/3)<=(2ab+1)/3", lambda a, b, c: (2*a*b+1)/3 - (a*b)**(2/3), P)

# T20
chk("T20", lambda a, b, c: a**3/(b+2*c) + b**3/(c+2*a) + c**3/(a+2*b) - 1, Xs)
ident("T20 sum a(b+2c)", a*(b+2*c) + b*(c+2*a) + c*(a+2*b) - 3*(a*b+b*c+c*a))

finish()
