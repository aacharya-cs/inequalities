"""Checks for chapters/arch/c2-calculus.tex and c2-calculus-sol.tex."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *

x, t, c, u = sp.symbols('x t c u', positive=True)
xr = sp.symbols('xr', real=True)
def tangent(f, m):
    return f.subs(x, m) + sp.diff(f, x).subs(x, m)*(x - m)
P = pos3(); X3 = norm_sum(pos3(), 3); X1 = norm_prod(pos3())

# T01
f = x/(x**2+3)
ident("T01 tangent", tangent(f, 1) - (x+1)/8)
ident("T01 gap", (x+1)/8 - f - (x-1)**2*(x+3)/(8*(x**2+3)))
ident("T01 f''", sp.diff(f, x, 2) - 2*x*(x**2-9)/(x**2+3)**3)
X4 = norm_sum(np.column_stack([pos3(), np.exp(rng.uniform(-4, 4, (N, 1)))]), 4)
X4 = np.vstack([X4, norm_sum(np.column_stack([np.full((1000, 3), 1e-9), np.ones((1000, 1))]), 4)])
chk("T01 4 vars", lambda a, b, c, d: 1 - sum(v/(v*v+3) for v in (a, b, c, d)), X4)
chk("T01 3 vars sum 3 <= 3/4", lambda a, b, c: 0.75 - sum(v/(v*v+3) for v in (a, b, c)), X3)

# T02
f = (3*x**2-x)/(1+x**2)
close("T02 f'(1/3)", sp.diff(f, x).subs(x, sp.Rational(1, 3)), 0.9)
ident("T02 gap", f - sp.Rational(3, 10)*(3*x-1) - (3*x-1)**2*(3-x)/(10*(1+x**2)))
chk("T02", lambda a, b, c: sum((3*v*v-v)/(1+v*v) for v in (a, b, c)), norm_sum(pos3(), 1))

# T03
f = x**3/(x**3+(3-x)**3)
ident("T03 denominator", x**3+(3-x)**3 - 9*(x**2-3*x+3))
ident("T03 tangent", tangent(f, 1) - (4*x-3)/9)
ident("T03 gap", f - (4*x-3)/9 - (x-1)**2*(3-x)/(3*(x**2-3*x+3)))
chk("T03", lambda a, b, c: a**3/(a**3+(b+c)**3) + b**3/(b**3+(c+a)**3) + c**3/(c**3+(a+b)**3) - 1/3, P)

# T04
f = x**2/(x**2+(3-x)**2)
ident("T04 tangent", tangent(f, 1) - (12*x-7)/25)
ident("T04 gap", f - (12*x-7)/25 - (x-1)**2*(63-24*x)/(25*(2*x**2-6*x+9)))
ident("T04 f'", sp.diff(f, x) - 6*x*(3-x)/(2*x**2-6*x+9)**2)
close("T04 f(21/8)", f.subs(x, sp.Rational(21, 8)), 49/50)
true("T04 tangent fails at 2.8", float((f - (12*x-7)/25).subs(x, 2.8)) < 0)
chk("T04", lambda a, b, c: a*a/(a*a+(b+c)**2) + b*b/(b*b+(c+a)**2) + c*c/(c*c+(a+b)**2) - 0.6, P)

# T05
f4 = x**2/(x**2+(4-x)**2)
ident("T05 tangent", tangent(f4, 1) - (12*x-7)/50)
ident("T05 gap", f4 - (12*x-7)/50 - 2*(x-1)**2*(14-3*x)/(25*(x**2-4*x+8)))
for n_, r_ in [(5, sp.Rational(115, 16)), (6, sp.Rational(51, 5))]:
    fn = x**2/(x**2+(n_-x)**2); g = sp.factor(sp.together(fn - tangent(fn, 1)))
    true(f"T05 n={n_} bad root {r_}", sp.simplify(g.subs(x, r_)) == 0 and r_ > n_)
Q = pos(4, N//2)
chk("T05", lambda a, b, c, d: sum(v*v/(v*v+(a+b+c+d-v)**2) for v in (a, b, c, d)) - 0.4, Q)

# T06
f = (x+2)/(x**2+2)
ident("T06 gap", (4-x)/3 - f - (x-1)**2*(2-x)/(3*(x**2+2)))
ident("T06 tangent", tangent(f, 1) - (4-x)/3)
ident("T06 max", (2+sp.sqrt(6))*(x**2+2) - 4*(x+2) - (2+sp.sqrt(6))*(x-(sp.sqrt(6)-2))**2)
close("T06 max value", f.subs(x, sp.sqrt(6)-2), (2+math.sqrt(6))/4)
true("T06 final", (10+3*math.sqrt(6))/6 < 3)
chk("T06", lambda a, b, c: 3 - sum((v+2)/(v*v+2) for v in (a, b, c)), X3)
chk("T06 f(a)<2/3 for a>2", lambda a: 2/3 - (a+2)/(a*a+2), rng.uniform(2, 3, (N, 1)))

# T07
g = x**2 - sp.sqrt(x) - sp.Rational(3, 2)*sp.log(x)
ident("T07 g'", sp.diff(g, x) - (4*x**2 - sp.sqrt(x) - 3)/(2*x))
ident("T07 factor", 4*u**4 - u - 3 - (u-1)*(4*u**3+4*u**2+4*u+3))
for n_ in [2, 3, 5]:
    W = norm_prod(pos(n_, N//4))
    chk(f"T07 n={n_}", lambda *c: (lambda W: (W**2).sum(1) - np.sqrt(W).sum(1))(np.column_stack(c)), W)
    for p_, q_ in [(3, 1), (1.5, 0.5), (2, 0)]:
        chk(f"T07 variation p={p_},q={q_},n={n_}", lambda *c: (lambda W: (W**p_).sum(1) - (W**q_).sum(1))(np.column_stack(c)), W)
chk("T07 g>=0", lambda v: v**2 - np.sqrt(v) - 1.5*np.log(v), np.exp(rng.uniform(-9, 5, (N, 1))))

# T08
g = (x-1)**2 - 1 - 4*sp.log(x/2)
ident("T08 g'", sp.diff(g, x) - 2*(x-2)*(x+1)/x)
Y = 1 + pos3(); Y = Y*(8/np.prod(Y, 1, keepdims=True))**(1/3); Y = Y[(Y > 1).all(1)] - 1
chk("T08", lambda a, b, c: a*a+b*b+c*c - 3, Y)

# T09
a, b = sp.symbols('a b', positive=True); cc = 1/(a*b)
p = a+b+cc; q = a*b + b*cc + cc*a
ident("T09 product", (a**2+a+1)*(b**2+b+1)*(cc**2+cc+1) - (p**2+p*q+q**2))
ident("T09 sum", (b**2+b+1)*(cc**2+cc+1) + (cc**2+cc+1)*(a**2+a+1) + (a**2+a+1)*(b**2+b+1) - (2*p**2+p*q+q**2-3*q))
chk("T09", lambda a, b, c: sum(1/(v*v+v+1) for v in (a, b, c)) - 1, X1)
true("T09 log tangent fails at 0.1", 1/3 - math.log(0.1)/3 > 1/(0.01+0.1+1))

# T10
for n_ in [3, 4, 5, 6, 7]:
    best = -1
    for m in range(2**n_):
        v = [(m >> i) & 1 for i in range(n_)]
        best = max(best, sum(v) - sum(v[i]*v[(i+1) % n_] for i in range(n_)))
    U = rng.uniform(0, 1, (N//4, n_))
    Fv = U.sum(1) - (U*np.roll(U, -1, 1)).sum(1)
    true(f"T10 n={n_} vertex max = floor(n/2), samples below", best == n_//2 and Fv.max() <= n_//2 + 1e-12)
for tt in [0, 0.3, 1]:
    v = [1, 0, 1, 0, tt]
    close(f"T10 n=5 edge t={tt}", sum(v) - sum(v[i]*v[(i+1) % 5] for i in range(5)), 2)

# T11
B = rng.uniform(1, 2, (N, 3)); B[:N//4] = rng.choice([1.0, 2.0], (N//4, 3))
chk("T11", lambda a, b, c: 10 - (a+b+c)*(1/a+1/b+1/c), B)
close("T11 (1,1,2)", 4*2.5, 10); close("T11 (1,2,2)", 5*2, 10)

# T12
C = rng.uniform(0, 1, (N, 3)); C[:N//4] = rng.choice([0.0, 1.0], (N//4, 3))
chk("T12", lambda a, b, c: a*a*b + b*b*c + c*c*a + 1 - (a*a+b*b+c*c), C)
A_, B_, C_ = sp.symbols('A B C')
ident("T12 identity", A_*(1-B_) + B_*(1-C_) + C_*(1-A_) - 1 + (1-A_)*(1-B_)*(1-C_) + A_*B_*C_)
E = rng.uniform(0, 1, N)
true("T12 edges are equalities", np.allclose(1**2*0 + 0 + E**2*1 + 1 - (1 + E**2), 0) and np.allclose(E**2*1 + 1*0 + 0 + 1 - (E**2 + 1), 0))
# full equality set: random points off the edges are strict
Fv = C[:, 0]**2*C[:, 1] + C[:, 1]**2*C[:, 2] + C[:, 2]**2*C[:, 0] + 1 - (C**2).sum(1)
on = ((np.isclose(C[:, 0], 1) & np.isclose(C[:, 1], 0)) | (np.isclose(C[:, 1], 1) & np.isclose(C[:, 2], 0)) | (np.isclose(C[:, 2], 1) & np.isclose(C[:, 0], 0)))
true("T12 equality only on edges (samples)", np.all(Fv[~on] > 1e-12) and np.allclose(Fv[on], 0))

# T13
h = sp.log(1+x) - 2*x/(2+x)
ident("T13 h'", sp.diff(h, x) - x**2/((1+x)*(2+x)**2))
h2 = x*(2+x)/(2*(1+x)) - sp.log(1+x)
ident("T13 companion h'", sp.diff(h2, x) - x**2/(2*(1+x)**2))
Z = np.exp(rng.uniform(-12, 8, (N, 1)))
chk("T13", lambda v: np.log1p(v) - 2*v/(2+v), Z)
chk("T13 companion", lambda v: v*(2+v)/(2*(1+v)) - np.log1p(v), Z)
true("T13 reverses on (-1,0)", math.log(1-0.5) < 2*(-0.5)/(2-0.5))

# T14
chk("T14", lambda v: (v+0.5)*np.log1p(1/v) - 1, np.exp(rng.uniform(-8, 6, (N, 1))))

# T15
hx = 2*sp.sin(xr) + sp.tan(xr) - 3*xr
ident("T15 h' in c", (2*c + 1/c**2 - 3) - (c-1)**2*(2*c+1)/c**2)
ident("T15 series", sp.series(hx, xr, 0, 7).removeO() - sp.Rational(3, 20)*xr**5)
Xa = rng.uniform(1e-4, math.pi/2 - 1e-6, (N, 1))
chk("T15", lambda v: 2*np.sin(v) + np.tan(v) - 3*v, Xa)

# T16 decoy
f = 1/(x**2-x+1)
ident("T16 gap triple root", f - (2-x) - (x-1)**3/(x**2-x+1))
from fractions import Fraction as Fr
fF = lambda v: 1/(v*v - v + 1)
v1 = 2*fF(Fr(3, 5)) + fF(Fr(9, 5)); v2 = 2*fF(Fr(6, 5)) + fF(Fr(3, 5))
true("T16 (0.6,0.6,1.8) > 3", v1 == Fr(3525, 1159) and v1 > 3)
true("T16 (1.2,1.2,0.6) < 3", v2 == Fr(1725, 589) and v2 < 3)
ts = np.linspace(0.001, 1.499, 300000); gv = 2/(ts*ts-ts+1) + 1/((3-2*ts)**2-(3-2*ts)+1)
close("T16 two-equal max", gv.max(), 3.0456, tol=1e-4)
close("T16 argmax", ts[gv.argmax()], 0.649, tol=2e-3)
W = norm_sum(pos3(), 3); vW = sum(1/(W[:, i]**2 - W[:, i] + 1) for i in range(3))
true("T16 random sample max <= two-equal max", vW.max() <= gv.max() + 1e-9, f"{vW.max():.6f}")

# T17
U = rng.uniform(0, 1, N)
true("T17 min 6-4sqrt2", (U**3 + 2*(1-U)**3).min() >= 6 - 4*math.sqrt(2) - 1e-12)
a0, b0 = 2 - sp.sqrt(2), sp.sqrt(2) - 1
ident("T17 value", a0**3 + 2*b0**3 - (6 - 4*sp.sqrt(2)))
ident("T17 b0^3", b0**3 - (5*sp.sqrt(2) - 7))
ident("T17 slopes equal", 3*a0**2 - 6*b0**2)
x0 = sp.symbols('x0', positive=True)
ident("T17 cubic tangent", x**3 - x0**3 - 3*x0**2*(x-x0) - (x-x0)**2*(x+2*x0))

# T18
chk("T18", lambda a, b, c: 1 - 1/(a+2) - 1/(b+2) - 1/(c+2), X1)
a_, b_, c_ = sp.symbols('a_ b_ c_')
pp = a_+b_+c_; qq = a_*b_+b_*c_+c_*a_; rr = a_*b_*c_
ident("T18 product", (a_+2)*(b_+2)*(c_+2) - (rr + 2*qq + 4*pp + 8))
ident("T18 sum", (b_+2)*(c_+2) + (c_+2)*(a_+2) + (a_+2)*(b_+2) - (qq + 4*pp + 12))
true("T18 log tangent fails at e^3", 1/3 - 3/9 < 1/(math.exp(3)+2))

# T19
ident("T19 factor", sp.Rational(1, 3) + sp.Rational(4, 3)*xr**3 - xr - (xr+1)*(2*xr-1)**2/3)
ident("T19 cubic for t", 2*xr**3 + 3*xr**2 - 1 - (xr+1)**2*(2*xr-1))
for n_ in [2, 3, 9, 10]:
    V = rng.uniform(-1, 1, (N//4, n_)); s3 = (V**3).sum(1)
    V[:, 0] = np.cbrt(np.clip(V[:, 0]**3 - s3, -1, 1)); ok = np.isclose((V**3).sum(1), 0, atol=1e-9)
    true(f"T19 n={n_} samples", np.all(V[ok].sum(1) <= n_/3 + 1e-9))
close("T19 equality n=9", -1 + 8*0.5, 3); close("T19 cubes n=9", -1 + 8/8, 0)

# T20
chk("T20", lambda v: np.tan(v) - v - v**3/3, Xa)
ident("T20 h'", sp.diff(sp.tan(xr) - xr - xr**3/3, xr) - (sp.tan(xr)**2 - xr**2))

finish()
