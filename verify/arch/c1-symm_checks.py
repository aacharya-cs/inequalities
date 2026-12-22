import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of section c1-symm
from itertools import combinations
a, b, c, d, t, r = sp.symbols('a b c d t r', real=True)
def e(k, X): return sum(np.prod(X[:, list(cc)], 1) for cc in combinations(range(X.shape[1]), k))
def sq2norm(X, s=3.0):  # scale so that ab+bc+ca = s
    return X * np.sqrt(s / e(2, X))[:, None]
P3 = pos3()
Q3 = sq2norm(pos3())
S3 = norm_sum(pos3(), 3.0)
R1 = norm_prod(pos3())
# T01
chk("T01 (a+b)(b+c)(c+a) >= 2p+2 | q=3", lambda a,b,c: (a+b)*(b+c)*(c+a)-2*(a+b+c)-2, Q3)
chk("T01 variation lambda=3", lambda a,b,c: (a+b)*(b+c)*(c+a)-3*(a+b+c)+1, Q3)
X = sq2norm(np.array([[100.0, 0.01, 0.01]])); aa, bb, cc = X[0]
true("T01 lambda=4 fails", (aa+bb)*(bb+cc)*(cc+aa) < 4*(aa+bb+cc)+8-12)
ident("T01 pq-r", (a+b)*(b+c)*(c+a) - ((a+b+c)*(a*b+b*c+c*a) - a*b*c))
# T02
chk("T02 (sum a^2)/3 >= abc", lambda a,b,c: (a*a+b*b+c*c)/3 - a*b*c, S3)
# T03
chk("T03 sum 1/a^2 >= sum a | abc=1", lambda a,b,c: 1/a**2+1/b**2+1/c**2-(a+b+c), R1)
ident("T03 dictionary", (a**2*b**2+b**2*c**2+c**2*a**2) - ((a*b+b*c+c*a)**2 - 2*(a+b+c)*a*b*c))
# T04
g = t**3 - 6*t**2 + 9*t
ident("T04 g factor", g - t*(t-3)**2)
ident("T04 g-4 factor", g - 4 - (t-1)**2*(t-4))
ident("T04 g'", sp.diff(g, t) - 3*(t-1)*(t-3))
def real_roots(coeffs): return np.sum(np.abs(np.roots(coeffs).imag) < 1e-7)
ok = all(real_roots([1, -6, 9, -rv]) == 3 for rv in np.linspace(0.001, 3.999, 200))
ok2 = all(real_roots([1, -6, 9, -rv]) == 1 for rv in list(np.linspace(-3, -0.01, 50)) + list(np.linspace(4.01, 10, 50)))
true("T04 three real roots iff 0<=r<=4", ok and ok2)
close("T04 sum cubes at r=4", 1+1+64, 54+3*4); close("T04 sum cubes at r=0", 0+27+27, 54)
# T05
ident("T05 discriminant", (4-a)**2 - 4*(a**2-4*a+5) + (3*a-2)*(a-2))
A0 = rng.uniform(-3, 5, N); disc = (4-A0)**2-4*(A0**2-4*A0+5)
true("T05 range", np.all((disc >= -1e-12) == ((A0 >= 2/3-1e-12) & (A0 <= 2+1e-12))))
close("T05 bc at a=2/3", sp.Rational(4,9)-sp.Rational(8,3)+5, sp.Rational(25,9))
# T06
ident("T06 r=16 factor", t**3-12*t-16 - (t+2)**2*(t-4))
Y = reals(3); Y = Y - Y.mean(1, keepdims=True); Y = Y*np.sqrt(24/(Y**2).sum(1))[:, None]
v = (Y**3).sum(1)
true("T06 range [-48,48]", v.max() <= 48+1e-9 and v.min() >= -48-1e-9, f"[{v.min():.4f},{v.max():.4f}]")
close("T06 max", 64-8-8, 48); close("T06 constraint", 16+4+4, 24)
# T07
s = 1/math.sqrt(3)
close("T07 max r", s*(1-s*s), 2*math.sqrt(3)/9)
gg = lambda x: x**3-3*x**2+2*x
close("T07 g(1-s)", gg(1-s), 2*math.sqrt(3)/9); close("T07 g(1+s)", gg(1+s), -2*math.sqrt(3)/9)
# sample nonneg triples with p=3,q=2: a free, b,c from quadratic
A1 = rng.uniform(0, 3, N); B = 3-A1; C = 2-A1*B; D = B*B-4*C; m = D >= 0
bb = (B[m]+np.sqrt(D[m]))/2; cc = (B[m]-np.sqrt(D[m]))/2; A1 = A1[m]; m2 = cc >= 0
rr = A1[m2]*bb[m2]*cc[m2]
true("T07 range [0, 2sqrt3/9]", rr.min() >= -1e-12 and rr.max() <= 2*math.sqrt(3)/9+1e-12, f"[{rr.min():.4g},{rr.max():.6f}]")
close("T07 max triple", (1-s)**2*(1+2*s), 2*math.sqrt(3)/9)
close("T07 max triple q", (1-s)**2+2*(1-s)*(1+2*s), 2)
# T08
y1, y2, y3, y4 = sp.symbols('y1:5', real=True); ys = [y1, y2, y3, y4]
E1 = sum(ys); E2 = sum(ys[i]*ys[j] for i in range(4) for j in range(i+1, 4))
ident("T08 near-end identity", 3*E1**2-8*E2 - sum((ys[i]-ys[j])**2 for i in range(4) for j in range(i+1, 4)))
Z = reals(4)
def coeffs(Z):
    E = [e(k, Z) for k in range(1, 5)]
    return -E[0], E[1], -E[2], E[3]   # a, b, c, d
A_, B_, C_, D_ = coeffs(Z)
true("T08 3c^2>=8bd (real roots)", np.min(3*C_**2-8*B_*D_) >= -1e-6*np.max(np.abs(3*C_**2)))
true("T08 4b^2>=9ac", np.min(4*B_**2-9*A_*C_) >= -1e-6*np.max(np.abs(4*B_**2)))
true("T08 3a^2>=8b", np.min(3*A_**2-8*B_) >= -1e-9)
ident("T08 equality (x-t)^4", 3*(-4*t**3)**2 - 8*(6*t**2)*t**4)
# T09
true("T09 forced", 3*16-8*6 == 0)
# T10
ex = (((a-b)*(b-c)*(c-a))**2 - (-4*(a*b+b*c+c*a)**3 - 27*(a*b*c)**2)).subs(c, -a-b)
ident("T10 discriminant identity (p=0)", ex)
ident("T10 -4q^3 = (sum a^2)^3/2", (-4*(a*b+b*c+c*a)**3 - (a**2+b**2+c**2)**3/2).subs(c, -a-b))
Y = reals(3); Y = Y - Y.mean(1, keepdims=True)
chk("T10 (sum a^2)^3 >= 54 (abc)^2", lambda a,b,c: (a*a+b*b+c*c)**3 - 54*(a*b*c)**2, Y)
close("T10 equality two equal", (1+1+4)**3, 54*(1*1*(-2))**2)
close("T10 link to T06", math.sqrt(24**3/54), 16)
# T11
X4 = pos(4); X4 = X4 * (4/e(3, X4))[:, None]**(1/3)
true("T11 e3 normalised", np.allclose(e(3, X4), 4))
chk("T11 e1>=4", lambda *c: e(1, np.column_stack(c)) - 4, X4)
chk("T11 e2>=6", lambda *c: e(2, np.column_stack(c)) - 6, X4)
chk("T11 e4<=1", lambda *c: 1 - e(4, np.column_stack(c)), X4)
# T12
for n in [3, 4, 5, 6]:
    Xn = pos(n, N//4)
    chk(f"T12 e1e2 >= 3n/(n-2) e3, n={n}", lambda *c: e(1, np.column_stack(c))*e(2, np.column_stack(c)) - 3*n/(n-2)*e(3, np.column_stack(c)), Xn)
    close(f"T12 constant n={n}", n*math.comb(n, 2)/math.comb(n, 3), 3*n/(n-2))
# T13
for n in [2, 3, 4, 6]:
    Xn = pos(n, N//4); Xn = Xn*np.sqrt(math.comb(n, 2)/e(2, Xn))[:, None]
    chk(f"T13 sum 1/x >= n, n={n}", lambda *c: sum(1/ci for ci in c) - n, Xn)
# T14
for n in [2, 3, 5]:
    Xn = pos(n, N//4)
    chk(f"T14 prod(1+x) >= (1+G)^n, n={n}", lambda *c: np.prod([1+ci for ci in c], 0) - (1+np.prod(c, 0)**(1/n))**n, Xn)
# T15
Y = reals(3); Y = Y - Y.mean(1, keepdims=True) + 1
chk("T15 real x+y+z=3 => q<=3", lambda x,y,z: 3-(x*y+y*z+z*x), Y)
# T16
true("T16 (2,2,1/4)", 2+2+0.25 < 4+0.5+0.5); true("T16 (1/2,1/2,4)", 0.5+0.5+4 > 0.25+2+2)
chk("T16 p^2>=3q", lambda a,b,c: (a+b+c)**2-3*(a*b+b*c+c*a), R1)
chk("T16 q^2>=3p", lambda a,b,c: (a*b+b*c+c*a)**2-3*(a+b+c), R1)
# T17
ident("T17 factor", t**3-t**2+t-1 - (t-1)*(t**2+1))
true("T17 p^2<3q", 1 < 3)
# T18
ident("T18 min factor", t**3-t**2+sp.Rational(4,27) - (t-sp.Rational(2,3))**2*(t+sp.Rational(1,3)))
Y = reals(3)
# parametrise a+b+c=1, a^2+b^2+c^2=1: centre (1/3)(1,1,1), radius sqrt(2/3) circle
th = rng.uniform(0, 2*math.pi, N); u1 = np.array([1, -1, 0])/math.sqrt(2); u2 = np.array([1, 1, -2])/math.sqrt(6)
Pts = 1/3 + math.sqrt(2/3)*(np.cos(th)[:, None]*u1 + np.sin(th)[:, None]*u2)
true("T18 constraint", np.allclose(Pts.sum(1), 1) and np.allclose((Pts**2).sum(1), 1))
v = (Pts**3).sum(1)
true("T18 range [5/9,1]", v.min() >= 5/9-1e-9 and v.max() <= 1+1e-9, f"[{v.min():.6f},{v.max():.6f}]")
close("T18 min value", (2/3)**3*2+(-1/3)**3, 5/9)
# T19
chk("T19 p>=3,q>=3 | r=1", lambda a,b,c: np.minimum(a+b+c-3, a*b+b*c+c*a-3), R1)
# T20
chk("T20 q^3 >= 27 r^2", lambda a,b,c: (a*b+b*c+c*a)**3-27*(a*b*c)**2, P3)

# Olympiad problems
for n in [3, 4, 5]:
    Xn = pos(n, N//4)
    for kk in range(1, n):
        chk(f"O1 APMO1990 n={n} k={kk}", lambda *c: e(kk, np.column_stack(c))*e(n-kk, np.column_stack(c)) - math.comb(n, kk)**2*e(n, np.column_stack(c)), Xn)
U = reals(3)
def viet(u, v, w):
    A = -(u+v+w); Bc = u*v+v*w+w*u; Cc = -u*v*w
    return 6*A**3 + 10*(A*A-2*Bc)**1.5 - (12*A*Bc + 27*Cc)
chk("O2 Vietnam2002", viet, U)
ident("O2 CS product", (9+2*t)*(t**2-4*t+8) - (100+(t+2)**2*(2*t-7)))
close("O2 equality", viet(np.array([2.0]), np.array([2.0]), np.array([-1.0]))[0], 0)
ident("O2 6p^3-12pq = 6pQ", 6*(a+b+c)**3 - 12*(a+b+c)*(a*b+b*c+c*a) - 6*(a+b+c)*(a**2+b**2+c**2))
Rr = rng.uniform(-50, 2001-0.25, (N, 3))
true("O3 Russia2001 roots below 2001-1/4", np.min(np.prod(2001-Rr, 1)) > 1/64)
close("O3 vertex", 2001-0.25, sp.Rational(8003, 4))
# O4: no n-tuple with all < 2, sum >= n, squares >= n^2 (sample)
for n in [4, 5, 7]:
    Z = rng.uniform(-3*n, 2, (N, n)); m = Z.sum(1) >= n
    true(f"O4 USAMO1999 n={n}", not np.any((Z[m]**2).sum(1) >= n*n), f"{m.sum()} samples")
close("O4 sharp", 3*4+4, 16)
finish()
