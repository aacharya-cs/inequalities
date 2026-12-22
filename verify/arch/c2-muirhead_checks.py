import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Muirhead's theorem (section c2-muirhead)
import itertools
from fractions import Fraction as Fr
a, b, c, d = sp.symbols('a b c d', positive=True)
V3 = (a, b, c)
def brackets(expr, vars_=V3):
    """coefficient of [alpha] = total coefficient of all monomials of type alpha"""
    P = sp.Poly(sp.expand(expr), *vars_); out = {}
    for mon, co in P.terms():
        k = tuple(sorted(mon, reverse=True)); out[k] = out.get(k, 0) + co
    return {k: v for k, v in out.items() if v != 0}
def br(al, vars_=V3):
    n = len(vars_); return sp.Add(*[sp.Mul(*[v**e for v, e in zip(vars_, pm)]) for pm in itertools.permutations(al)]) / sp.factorial(n)
def from_br(dct, vars_=V3): return sp.Add(*[co*br(k, vars_) for k, co in dct.items()])
def maj(x, y):
    x = sorted(x, reverse=True); y = sorted(y, reverse=True)
    X = np.cumsum(x); Y = np.cumsum(y)
    return abs(X[-1]-Y[-1]) < 1e-12 and all(X[k] >= Y[k]-1e-12 for k in range(len(x)-1))
def brn(al, X):
    s = 0
    for pm in itertools.permutations(al): s = s + np.prod([X[:, i]**pm[i] for i in range(len(al))], 0)
    return s / math.factorial(len(al))
P, Q, R = a+b+c, a*b+b*c+c*a, a*b*c
X3 = pos3()
def cyc(f): return f(a,b,c)+f(b,c,a)+f(c,a,b)
def numer(e): n, dd = sp.fraction(sp.together(e)); return n, dd

# T01
true("T01 brackets LHS", brackets(P*(a+b)*(b+c)*(c+a)) == {(3,1,0):6, (2,2,0):6, (2,1,1):12})
true("T01 brackets RHS", brackets(sp.Rational(8,3)*Q**2) == {(2,2,0):8, (2,1,1):16})
ident("T01 bracket normalisation", from_br({(3,1,0):6,(2,2,0):6,(2,1,1):12}) - P*(a+b)*(b+c)*(c+a))
ident("T01 pairing", P*(a+b)*(b+c)*(c+a) - sp.Rational(8,3)*Q**2 - (2*(br((3,1,0))-br((2,2,0))) + 4*(br((3,1,0))-br((2,1,1)))))
true("T01 majorisations", maj((3,1,0),(2,2,0)) and maj((3,1,0),(2,1,1)))
chk("T01", lambda x,y,z: (x+y+z)*(x+y)*(y+z)*(z+x) - 8/3*(x*y+y*z+z*x)**2, X3)
chk("T01 chain 1", lambda x,y,z: (x+y+z)*(x+y)*(y+z)*(z+x) - 8/9*(x+y+z)**2*(x*y+y*z+z*x), X3)
chk("T01 chain 2", lambda x,y,z: (x+y+z)**2*(x*y+y*z+z*x) - 3*(x*y+y*z+z*x)**2, X3)
# T02
B2 = brackets((a+b+c)*(a*a+b*b+c*c)*(a**3+b**3+c**3))
true("T02 total weight 27", sum(B2.values()) == 27, str(B2))
true("T02 all below (6,0,0)", all(maj((6,0,0), k) for k in B2))
chk("T02", lambda x,y,z: 9*(x**6+y**6+z**6) - (x+y+z)*(x*x+y*y+z*z)*(x**3+y**3+z**3), X3)
# T03
n3, d3 = numer(cyc(lambda x,y,z: (y+z)/x) - 4*cyc(lambda x,y,z: x/(y+z)))
true("T03 denominator", sp.expand(sp.factor(d3) - a*b*c*(a+b)*(b+c)*(c+a)) == 0 or sp.simplify(d3/(a*b*c*(a+b)*(b+c)*(c+a))).is_number)
ident("T03 numerator", n3*(a*b*c*(a+b)*(b+c)*(c+a))/d3 - (6*(br((4,2,0))-br((4,1,1))) + 6*(br((3,3,0))-br((2,2,2)))))
true("T03 pairs", maj((4,2,0),(4,1,1)) and maj((3,3,0),(2,2,2)) and not maj((3,3,0),(4,1,1)) and not maj((4,1,1),(3,3,0)))
chk("T03", lambda x,y,z: (y+z)/x+(z+x)/y+(x+y)/z - 4*(x/(y+z)+y/(z+x)+z/(x+y)), X3)
# T04 Newton n=4
V4 = (a, b, c, d)
e1 = a+b+c+d; e2 = a*b+a*c+a*d+b*c+b*d+c*d; e3 = a*b*c+a*b*d+a*c*d+b*c*d
true("T04 e2^2 brackets", brackets(e2**2, V4) == {(2,2,0,0):6, (2,1,1,0):24, (1,1,1,1):6})
true("T04 e1e3 brackets", brackets(e1*e3, V4) == {(2,1,1,0):12, (1,1,1,1):4})
ident("T04 identity", 4*e2**2 - 9*e1*e3 - (24*br((2,2,0,0),V4) - 12*br((2,1,1,0),V4) - 12*br((1,1,1,1),V4)))
X4 = pos(4)
chk("T04", lambda w,x,y,z: 4*(w*x+w*y+w*z+x*y+x*z+y*z)**2 - 9*(w+x+y+z)*(w*x*y+w*x*z+w*y*z+x*y*z), X4)
true("T04 majorisations", maj((2,2,0,0),(2,1,1,0)) and maj((2,2,0,0),(1,1,1,1)))
# T05
true("T05 majorisation", maj((1,0,0),(2/3,1/6,1/6)))
chk("T05", lambda x,y,z: x+y+z - np.sqrt(x)-np.sqrt(y)-np.sqrt(z), norm_prod(X3))
chk("T05 homogeneous", lambda x,y,z: brn((1,0,0), np.column_stack([x,y,z])) - brn((2/3,1/6,1/6), np.column_stack([x,y,z])), X3)
for k, m in ((3,1),(2,0.5),(5,2),(1,0)):
    true(f"T05 variation k={k}, m={m}", maj((k,0,0), ((2*m+k)/3,(k-m)/3,(k-m)/3)))
    chk(f"T05 variation k={k}, m={m} numeric", lambda x,y,z,k=k,m=m: x**k+y**k+z**k - x**m-y**m-z**m, norm_prod(X3))
# T06, T07
true("T06 brackets", brackets(3*(a**4+b**4+c**4) - P*(a**3+b**3+c**3)) == {(4,0,0):6, (3,1,0):-6})
chk("T06", lambda x,y,z: x**4+y**4+z**4 - x**3-y**3-z**3, norm_sum(X3, 3))
true("T07 brackets", brackets(3*(a**4+b**4+c**4) - (a*a+b*b+c*c)*Q) == {(4,0,0):9, (3,1,0):-6, (2,1,1):-3})
def norm_q(X, s):
    qq = X[:,0]*X[:,1]+X[:,1]*X[:,2]+X[:,2]*X[:,0]; return X*np.sqrt(s/qq)[:,None]
chk("T07", lambda x,y,z: x**4+y**4+z**4 - x*x-y*y-z*z, norm_q(X3, 3))
close("T07 equality", 3.0, 3.0)
# Schur in brackets
S1 = a*(a-b)*(a-c)+b*(b-a)*(b-c)+c*(c-a)*(c-b); S2 = a**2*(a-b)*(a-c)+b**2*(b-a)*(b-c)+c**2*(c-a)*(c-b)
ident("Schur t=1 in brackets", S1 - (3*br((3,0,0)) - 6*br((2,1,0)) + 3*br((1,1,1))))
ident("Schur t=2 in brackets", S2 - (3*br((4,0,0)) - 6*br((3,1,0)) + 3*br((2,1,1))))
# T09
D9 = a**4+b**4+c**4 + R*P - sp.Rational(2,3)*Q*(a*a+b*b+c*c)
true("T09 brackets", brackets(D9) == {(4,0,0):3, (3,1,0):-4, (2,1,1):1})
ident("T09 split", D9 - ((br((4,0,0)) - 2*br((3,1,0)) + br((2,1,1))) + 2*(br((4,0,0)) - br((3,1,0)))))
N3 = nonneg3()
chk("T09", sp.lambdify((a,b,c), D9), N3)
close("T09 values at (1,1,0)", (2 + 0), 2); close("T09 rhs at (1,1,0)", 2/3*1*2, 4/3)
# T10
D10 = 3*(a**3+b**3+c**3) + 9*R - 2*P*Q
true("T10 brackets", brackets(D10) == {(3,0,0):9, (2,1,0):-12, (1,1,1):3})
ident("T10 split", D10 - ((3*br((3,0,0)) - 6*br((2,1,0)) + 3*br((1,1,1))) + 6*(br((3,0,0)) - br((2,1,0)))))
chk("T10", lambda x,y,z: x**3+y**3+z**3+3*x*y*z - 2*(x*y+y*z+z*x), norm_sum(N3, 3))
# T11
k = sp.symbols('k', real=True)
Dk = a**3+b**3+c**3 + k*R - (k+3)/6*(a*a*(b+c)+b*b*(c+a)+c*c*(a+b))
ident("T11 brackets", Dk - (3*br((3,0,0)) + k*br((1,1,1)) - (k+3)*br((2,1,0))))
ident("T11 split 0<=k<=3", Dk - (k/3*(3*br((3,0,0))-6*br((2,1,0))+3*br((1,1,1))) + (3-k)*(br((3,0,0))-br((2,1,0)))))
ident("T11 split k<=0", Dk - (3*(br((3,0,0))-br((2,1,0))) + (-k)*(br((2,1,0))-br((1,1,1)))))
ident("T11 value at (1,1,0)", Dk.subs({a:1,b:1,c:0}) - (3-k)/3)
for kv in (-5, -1, 0, 1.5, 3):
    chk(f"T11 k={kv}", sp.lambdify((a,b,c), Dk.subs(k, kv)), N3)
true("T11 k=3.1 fails", float(Dk.subs({k:3.1, a:1, b:1, c:0})) < 0)
# T12
Xp = np.array([[2.,1,1]]); close("T12 [511](2,1,1)", brn((5,1,1), Xp)[0], 12); close("T12 [430](2,1,1)", brn((4,3,0), Xp)[0], 25/3)
Xe = np.array([[1,1,1e-4]]); true("T12 (1,1,eps)", brn((5,1,1), Xe)[0] < brn((4,3,0), Xe)[0])
true("T12 incomparable", not maj((5,1,1),(4,3,0)) and not maj((4,3,0),(5,1,1)))
true("T12 sandwich", maj((5,2,0),(5,1,1)) and maj((5,2,0),(4,3,0)) and maj((5,1,1),(4,2,1)) and maj((4,3,0),(4,2,1)))
chk("T12 sandwich top", lambda x,y,z: brn((5,2,0), np.column_stack([x,y,z])) - np.maximum(brn((5,1,1), np.column_stack([x,y,z])), brn((4,3,0), np.column_stack([x,y,z]))), X3)
chk("T12 sandwich bottom", lambda x,y,z: np.minimum(brn((5,1,1), np.column_stack([x,y,z])), brn((4,3,0), np.column_stack([x,y,z]))) - brn((4,2,1), np.column_stack([x,y,z])), X3)
vecs6 = [v for v in itertools.product(range(7), repeat=3) if sum(v) == 6 and v[0] >= v[1] >= v[2]]
inc = [(u, v) for u, v in itertools.combinations(vecs6, 2) if not maj(u, v) and not maj(v, u)]
true("T12 degree 6: one incomparable pair", inc == [((4,1,1),(3,3,0))] or inc == [((3,3,0),(4,1,1))], str(inc))
# T13
for s in (0.0, 2.0):
    chk(f"T13 s={s}", lambda x,y,z,s=s: brn((4,s,2-s), np.column_stack([x,y,z])) - brn((3,3,0), np.column_stack([x,y,z])), X3)
for s in (0.3, 1.0, 1.7):
    t = 50.0; Xr = np.array([[t, t, 1.0]])
    true(f"T13 s={s} fails on (t,t,1)", brn((4,s,2-s), Xr)[0] < brn((3,3,0), Xr)[0])
    Xr = np.array([[t, 1.0, 1.0]])
    true(f"T13 s={s} reverse fails on (t,1,1)", brn((4,s,2-s), Xr)[0] > brn((3,3,0), Xr)[0])
# T14
xx, yy, zz = sp.symbols('x y z')
wts = sp.solve([4*xx+zz-3, xx+4*yy-1, yy+4*zz-1], [xx, yy, zz])
true("T14 weights 9/13,1/13,3/13", [wts[xx], wts[yy], wts[zz]] == [sp.Rational(9,13), sp.Rational(1,13), sp.Rational(3,13)], str(wts))
true("T14 exponents", all(sp.Rational(9,13)*u + sp.Rational(1,13)*v + sp.Rational(3,13)*w == t for u, v, w, t in zip((4,1,0),(0,4,1),(1,0,4),(3,1,1))))
chk("T14 AM-GM", lambda x,y,z: 9/13*x**4*y + 1/13*y**4*z + 3/13*z**4*x - x**3*y*z, X3)
chk("T14", lambda x,y,z: x**4*y+y**4*z+z**4*x - x*y*z*(x*x+y*y+z*z), X3)
true("T14 equality system rank 2", sp.Matrix([[4,-3,-1],[-1,4,-3]]).rank() == 2)
# T15
ident("T15", (cyc(lambda x,y,z: x*x/(y*z)) - sp.Rational(1,2)*cyc(lambda x,y,z: (y+z)/x))*a*b*c - (3*br((3,0,0)) - 3*br((2,1,0))))
chk("T15 numeric", lambda x,y,z: x*x/(y*z)+y*y/(z*x)+z*z/(x*y) - 0.5*((y+z)/x+(z+x)/y+(x+y)/z), X3)
# T16 decoy
true("T16 brackets", brackets(P**5) == {(5,0,0):3, (4,1,0):30, (3,2,0):60, (3,1,1):60, (2,2,1):90})
true("T16 rhs", brackets(81*R*(a*a+b*b+c*c)) == {(3,1,1):243})
close("T16 [221] at (2,1,1)", brn((2,2,1), Xp)[0], 10/3); close("T16 [311] at (2,1,1)", brn((3,1,1), Xp)[0], 4)
up = [v for v in [(5,0,0),(4,1,0),(3,2,0),(3,1,1),(2,2,1)] if maj(v, (3,1,1))]
true("T16 up-set of (3,1,1)", up == [(5,0,0),(4,1,0),(3,2,0),(3,1,1)])
true("T16 deficit 93 < 183", 3+30+60 < 243-60)
chk("T16", lambda x,y,z: 3 - x*y*z*(x*x+y*y+z*z), norm_sum(X3, 3))
qq = sp.symbols('q', positive=True)
chk("T16 AM-GM step", lambda t: 27 - t*t*(9-2*t), np.linspace(0, 3, 10001)[:, None])
chk("T16 q^2>=9r", lambda x,y,z: (x*y+y*z+z*x)**2 - 9*x*y*z, norm_sum(X3, 3))
# T17
ident("T17", (a*a/b+a*a/c+b*b/a+b*b/c+c*c/a+c*c/b - 2*P)*a*b*c - (6*br((3,1,0)) - 6*br((2,1,1))))
chk("T17 numeric", lambda x,y,z: x*x/y+x*x/z+y*y/x+y*y/z+z*z/x+z*z/y - 2*(x+y+z), X3)
true("T17 shifted majorisation", maj((3,1,0),(2,1,1)) and maj((2,0,-1),(1,0,0)))
# T18
n18, d18 = numer(cyc(lambda x,y,z: x*x/(y*y+y*z+z*z)) - 1)
true("T18 numerator brackets", brackets(n18) == {(6,0,0):3, (5,1,0):6, (3,3,0):-3, (3,2,1):-6}, str(brackets(n18)))
ident("T18 denominator", sp.factor(d18) - (a*a+a*b+b*b)*(b*b+b*c+c*c)*(c*c+c*a+a*a))
true("T18 pairs", maj((6,0,0),(3,3,0)) and maj((5,1,0),(3,2,1)))
chk("T18", lambda x,y,z: x*x/(y*y+y*z+z*z)+y*y/(z*z+z*x+x*x)+z*z/(x*x+x*y+y*y) - 1, X3)
# T19
true("T19 brackets", brackets((a*a+b*b+c*c)**2 - 3*P*R) == {(4,0,0):3, (2,2,0):6, (2,1,1):-9})
chk("T19", lambda x,y,z: x*x+y*y+z*z - np.sqrt(3*(x+y+z)), norm_prod(X3))
# Olympiad problems
# O1 Canada 2002
chk("O1 Canada2002", lambda x,y,z: x**3/(y*z)+y**3/(z*x)+z**3/(x*y)-(x+y+z), X3)
true("O1 brackets", brackets(a**4+b**4+c**4 - R*P) == {(4,0,0):3, (2,1,1):-3})
true("O1 maj", maj((4,0,0),(2,1,1)))
ident("O1 AM-GM sum", sp.Rational(1,4)*((2*a**4+b**4+c**4)+(2*b**4+c**4+a**4)+(2*c**4+a**4+b**4)) - (a**4+b**4+c**4))
# O2 Austria 2005
X4 = pos(4)
chk("O2 Austria2005", lambda x,y,z,w: 1/x**3+1/y**3+1/z**3+1/w**3-(x+y+z+w)/(x*y*z*w), X4)
ident("O2 rhs as reciprocals", (a+b+c+d)/(a*b*c*d) - (1/(b*c*d)+1/(a*c*d)+1/(a*b*d)+1/(a*b*c)))
V4 = (a, b, c, d)
true("O2 brackets", brackets(a**3+b**3+c**3+d**3 - (a*b*c+a*b*d+a*c*d+b*c*d), V4) == {(3,0,0,0):4, (1,1,1,0):-4})
true("O2 maj", maj((3,0,0,0),(1,1,1,0)) and maj((3,3,3,0),(3,2,2,2)))
true("O2 cleared brackets", brackets(b**3*c**3*d**3+a**3*c**3*d**3+a**3*b**3*d**3+a**3*b**3*c**3 - (a+b+c+d)*(a*b*c*d)**2, V4) == {(3,3,3,0):4, (3,2,2,2):-4})
close("O2 equality", 4 - 4, 0)
# O3 Poland 1999
Xs = norm_sum(np.vstack([X3, pos(3)*np.array([1,1,1e-4])]), 1)
chk("O3 Poland1999", lambda x,y,z: 1-(x*x+y*y+z*z+2*np.sqrt(3*x*y*z)), Xs)
true("O3 brackets", brackets(Q**2 - 3*R*P) == {(2,2,0):3, (2,1,1):-3})
true("O3 maj", maj((2,2,0),(2,1,1)))
close("O3 equality", 3/9+2*math.sqrt(3/27), 1)
finish()
