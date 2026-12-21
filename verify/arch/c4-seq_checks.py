import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
from fractions import Fraction as F
k, u, t, x = sp.symbols('k u t x', positive=True)
K = np.arange(1, 10**6 + 1, dtype=float)
def ps(terms): return np.cumsum(terms)
# T01  a_{n+1} = a_n - a_n^3
ident("T01 step identity", 1/(u*(1-u)**2) - 1/u - (2-u)/(1-u)**2)
ident("T01 split", (2-u)/(1-u)**2 - 2 - (3*u-2*u**2)/(1-u)**2)
U = np.linspace(1e-6, 0.25, 100001)
true("T01 0 < extra <= 16u/3", ((3*U-2*U**2)/(1-U)**2 > 0).all() and ((3*U-2*U**2)/(1-U)**2 <= 16*U/3 + 1e-15).all())
a = 0.5; ok = True; H = 0.0
for n in range(1, 20001):
    H += 1/n
    ok &= 2*n+2 - 1e-9 <= 1/a**2 <= 2*n+2 + 8/3*(H-1) + 1e-9
    a = a - a**3
true("T01 bounds n<=20000", ok)
# T02
Sv = 1.0; ok = True
for n in range(1, 100001):
    ok &= Sv >= math.sqrt(2*n-1) - 1e-12; Sv += 1/Sv
true("T02 S_n >= sqrt(2n-1)", ok)
# T03
xv = 1.0; ok = True
for n in range(1, 9001):
    if n >= 2: ok &= xv**3 >= 3*n+2 - 1e-9 and xv**3 < 3*n + 2 + math.log(n-1) + 1/9 + 1e-9
    if n == 9000: x9000 = xv
    xv = xv + 1/xv**2
true("T03 3n+2 <= x^3 < 3n+2+ln(n-1)+1/9", ok)
true("T03 30<x9000<30.01", 30 < x9000 < 30.01, f"{x9000}")
true("T03 3n-2 insufficient", 3*9000-2 < 27000 < 3*9000+2)
close("T03 30.01^3", 30.01**3, 27027.009)
ident("T03 cube expansion", sp.expand((x+1/x**2)**3) - (x**3 + 3 + 3/x**3 + 1/x**6))
# T04
ident("T04 polynomial identity", sp.expand(3 - (1-u/6+u**2/120)**2*(3+u) - u**2*(sp.Rational(1,5) - 13*u/360 + 37*u**2/14400 - u**3/14400)))
true("T04 coefficient margin", sp.Rational(1,5) - sp.Rational(13,360) - sp.Rational(1,14400) > 0)
X = np.linspace(1e-2, 1, 200001)
true("T04 sin <= Taylor5", (np.sin(X) <= X - X**3/6 + X**5/120).all())
true("T04 (*) on [0.01,1]", (1/np.sin(X)**2 - 1/X**2 > 1/3).all())
xv = 1.0; ok = True
for n in range(1, 20001):
    ok &= xv <= math.sqrt(3/(n+2)) + 1e-15; xv = math.sin(xv)
true("T04 x_n <= sqrt(3/(n+2))", ok)
# T05
Hn = ps(1/K); an = Hn - np.log(K); bn = Hn - np.log(K+1)
true("T05 a decreasing", (np.diff(an) < 0).all()); true("T05 b increasing", (np.diff(bn) > 0).all())
g = 0.5772156649
true("T05 b_n<gamma<a_n", (bn < g).all() and (an > g).all())
true("T05 numeric 0.44/0.74", 11/6 - math.log(4) > 0.447 and 11/6 - math.log(3) < 0.735)
# T06
S = ps(1/np.sqrt(K)); dn = S - 2*np.sqrt(K)
true("T06 d_n decreasing, > -2", (np.diff(dn) < 0).all() and (dn > -2).all())
# T07
ok = True; prod = 1.0
for n in range(1, 200001):
    prod *= (2*n-1)/(2*n); cn = math.sqrt(n)*prod
    if n > 1: ok &= cn > cprev
    ok &= cn < 1/math.sqrt(3); cprev = cn
true("T07 c_n increasing and < 1/sqrt3", ok)
# T08
lg = 0.0; ok = True
for n in range(1, 3001):
    lg += math.log(n); la = lg + n - (n+0.5)*math.log(n)
    ok &= 11/12 < la <= 1 + 1e-12 and (n == 1 or la < 1)
true("T08 Stirling bounds", ok)
ident("T08 t^2/(1-t^2)", (1/(2*k+1))**2/(1 - (1/(2*k+1))**2) - 1/(4*k*(k+1)))
Tt = np.linspace(1e-2, 1/3, 10000); L = np.log((1+Tt)/(1-Tt))/(2*Tt) - 1
true("T08 series bounds", (L > 0).all() and (L < Tt**2/(3*(1-Tt**2))).all())
# T09
S = ps(1/(2*K-1)**2); true("T09 < 5/4", (S < 1.25).all(), f"{S[-1]:.6f}")
ident("T09 factor", (2*k-1)**2 - 1 - 4*k*(k-1)); ident("T09 partial fractions", 1/(4*k*(k-1)) - (1/(k-1) - 1/k)/4)
true("T09 two-term head", (S < 89/72).all()); close("T09 89/72", 1+1/9+1/8, 89/72)
# T10
H = (1/K).sum(); true("T10 floor 14", math.floor(H) == 14, f"{H}")
true("T10 e^13<4.5e5, e^14>1.2e6", math.e**13 < 4.5e5 and math.e**14 > 1.2e6)
true("T10 plain window straddles", math.log(10**6+1) < 14 < 1 + math.log(10**6))
true("T10 kept-term lower", 1 + math.log((10**6+1)/2) > 14)
# T11
c4 = F(1) + F(1, 4) + F(4, 25) + F(100, 841)
a = F(1); seq = []
for i in range(4): seq.append(a); a = a + 1/a
true("T11 head values", seq == [F(1), F(2), F(5, 2), F(29, 10)] and 1.5 < c4 < 1.529)
close("T11 integral", 0.5*math.log(1998.5/8.5), 2.7300, 1e-3); true("T11 integral < 2.731", 0.5*math.log(1998.5/8.5) < 2.731)
true("T11 total", 1999 + 1.529 + 2.731 < 44.76**2)
av = 1.0
for n in range(1, 1000): av += 1/av
true("T11 a_1000 < 44.76", av < 44.76, f"{av}")
tail = sum(1/(2*kk+0.5) for kk in range(5, 1000)); true("T11 tail sum < integral", tail < 0.5*math.log(1998.5/8.5))
# T12
P = np.exp(ps(np.log1p(1/K**2))); true("T12 product < 2e^(2/3) < 3.9", (P < 2*math.exp(2/3)).all() and 2*math.exp(2/3) < 3.9 and 1.95**3 > math.e**2)
true("T12 naive fails", math.exp(5/3) > 4); close("T12 limit sinh(pi)/pi", P[-1], math.sinh(math.pi)/math.pi, 1e-5)
# T13
P = np.exp(ps(np.log1p(1/K**3))); true("T13 product < 2e^(1/4) < 3", (P < 2*math.exp(0.25)).all() and 2*1.29 < 3 and 1.29**4 > math.e)
true("T13 naive e^(5/4) > 3", math.exp(1.25) > 3)
# T14
Xh = np.linspace(0, 0.5, 100001); true("T14 ln(1-x) >= -x-x^2", (np.log1p(-Xh) >= -Xh - Xh**2 - 1e-15).all())
ident("T14 h'", sp.diff(sp.log(1-x)+x+x**2, x) - x*(1-2*x)/(1-x))
P = np.cumprod(1 - 0.5**np.arange(1, 200)); true("T14 product > 1/4", (P > 0.25).all() and 7/12 < 0.6 < math.log(2))
# T15
ok = True
for n in [1, 2, 3, 5, 10, 100, 1000, 10000]:
    kk = np.arange(1, n+1); lp = np.log1p(kk/n**2).sum()
    ok &= 0.5 < lp < 0.5 + 1/(2*n) and (n+1)*(2*n+1) <= 6*n*n
true("T15 bounds", ok)
# T16
xv = 1.0; ok = True; H = 0.0
for n in range(1, 2001):
    ok &= xv*xv >= n - 1e-9
    if n >= 2: ok &= xv*xv <= n + 0.25*(1 + math.log(n-1)) + 1e-9
    if n == 100: x100 = xv
    xv = xv + 1/(2*xv)
true("T16 bounds", ok); true("T16 x_100 < 10.1", x100 < 10.1 and 100 + 0.25*(1+math.log(99)) < 101.4)
# T17
S = ps(1/K**2)
true("T17 < 1.65 - 1/(n+1/2) for n>=3", (S[2:] < 1.65 - 1/(K[2:]+0.5)).all() and S[1] == 1.25)
true("T17 decoy 5/3 > 1.65", 5/3 > 1.65); close("T17 1+1/4+2/5", 1 + 0.25 + 0.4, 1.65)
# T18
xv = 1.0; ok = True
for n in range(1, 100001):
    y = math.sqrt(xv); ok &= y <= (n+1)/2 + 1e-9
    if n >= 2: ok &= y > (n+1)/2 - 5/16*(1 + math.log(n-1))
    if n == 100000: y100k = y
    xv = xv + math.sqrt(xv)
true("T18 bounds", ok); true("T18 x_n < n^2/4 at 1e5", y100k < 49998)
# T19
un = (Hn - np.log(K) - 1/(2*K))[:2000]
true("T19 u_n increasing, < gamma", (np.diff(un) > 0).all() and (un < g).all() and abs(un[0] - 0.5) < 1e-15)
# T20
ok = all((1+F(1, n))**(n+1) < (1+F(1, n-1))**n for n in range(2, 200)); true("T20 decreasing (exact, n<200)", ok)
ident("T20 ratio identity", sp.simplify(x**(2*7+1)/((x-1)**7*(x+1)**8) - (1+1/(x**2-1))**7*x/(x+1)))
finish()
