import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section c2-local (keys c2local-NN)
a, b, c, s, x, t = sp.symbols('a b c s x t', positive=True)
R = sp.Rational
X = pos3(); X0 = nonneg3()
# 01
f1 = lambda a,b,c: a**3/(a**3+(b+c)**3)
chk("01 sum", lambda a,b,c: f1(a,b,c)+f1(b,c,a)+f1(c,a,b)-R(1,3), X)
chk("01 term bound r=4", lambda a,b,c: f1(a,b,c)-a**4/(3*(a**4+b**4+c**4)), X)
close("01 derivative", sp.diff(t**3/(t**3+8), t).subs(t, 1), R(8,27))
ident("01 power mean", 4*(b**3+c**3)-(b+c)**3 - 3*(b+c)*(b-c)**2)
ident("01 AM-GM 4ab^3", a**4+3*b**4-4*a*b**3 - (a-b)**2*(a**2+2*a*b+3*b**2))
rk = lambda k: 3*k*2**k/(2*(1+2**k)); close("01 r(k=3)", rk(3), 4); close("01 r(k=2)", rk(2), 12/5); close("01 r(k=1)", rk(1), 1)
ident("01 k=1 identity", a/(a+b+c)+b/(a+b+c)+c/(a+b+c)-1)
S24 = lambda a,b,c: a**2.4+b**2.4+c**2.4
chk("01 k=2 term bound", lambda a,b,c: a*a/(a*a+(b+c)**2)-0.6*a**2.4/S24(a,b,c), X)
# 02
chk("02", lambda a,b,c: a/(a+2*np.sqrt(b*c))+b/(b+2*np.sqrt(c*a))+c/(c+2*np.sqrt(a*b))-1, X)
close("02 derivative", sp.diff(t/(t+2), t).subs(t,1), R(2,9))
# 03
g3 = lambda x,y,z: x/(x+np.sqrt((x+y)*(x+z)))
chk("03", lambda x,y,z: 1-g3(x,y,z)-g3(y,z,x)-g3(z,x,y), X)
chk("03 term", lambda x,y,z: np.sqrt(x)/(np.sqrt(x)+np.sqrt(y)+np.sqrt(z))-g3(x,y,z), X)
close("03 derivative", sp.diff(t/(2*t+1), t).subs(t,1), R(1,9))
# 04
U = norm_prod(pos3())
chk("04", lambda a,b,c: 1/np.sqrt(1+8*a)+1/np.sqrt(1+8*b)+1/np.sqrt(1+8*c)-1, U)
A_ = U[:5000]; xx, yy, zz = (A_**(-1/3)).T
true("04 substitution yz/x^2=a", np.allclose(yy*zz/xx**2, A_[:,0]))
chk("04 fudge in a", lambda a,b,c: 1/np.sqrt(1+8*a)-a**(-4/9)/(a**(-4/9)+b**(-4/9)+c**(-4/9)), U)
# 05
chk("05", lambda a,b,c: a**3/(a+b)**2+b**3/(b+c)**2+c**3/(c+a)**2-(a+b+c)/4, X)
ident("05 tangent", 4*a**3-(2*a-b)*(a+b)**2 - (a-b)**2*(2*a+b))
close("05 da", sp.diff(a**3/(a+b)**2, a).subs({a:1,b:1}), R(1,2))
true("05 a^4/(a^3+b^3) tangent fails at (1,0)", 1 < 5/4)
close("05 tangent of a^4/(a^3+b^3)", sp.diff(a**4/(a**3+b**3), a).subs({a:1,b:1}), R(5,4))
# 06 (new)
chk("06", lambda a,b,c: a**3/(a*a+(b+c)**2)+b**3/(b*b+(c+a)**2)+c**3/(c*c+(a+b)**2)-(a+b+c)/5, X)
ident("06 tangent", 25*a**3-(13*a-4*s)*(a**2+s**2) - (2*a-s)**2*(3*a+4*s))
close("06 da", sp.diff(a**3/(a**2+s**2), a).subs({a:1,s:2}), R(13,25)); close("06 ds", sp.diff(a**3/(a**2+s**2), s).subs({a:1,s:2}), R(-4,25))
close("06 eq", 3*R(1,5), R(3,5))
# 07
chk("07", lambda a,b,c: a**4/(a+b)**3+b**4/(b+c)**3+c**4/(c+a)**3-(a+b+c)/8, X)
ident("07 tangent", 16*a**4-(5*a-3*b)*(a+b)**3 - (a-b)**2*(11*a**2+10*a*b+3*b**2))
close("07 da", sp.diff(a**4/(a+b)**3, a).subs({a:1,b:1}), R(5,16))
# 08 (new)
X3 = norm_sum(pos3(), 3)
f8 = lambda a,b: a*a/np.sqrt(a*a+a*b+b*b)
chk("08", lambda a,b,c: f8(a,b)+f8(b,c)+f8(c,a)-np.sqrt(3), X3)
chk("08 term", lambda a,b,c: f8(a,b)-(3*a-b)/(2*np.sqrt(3)), X)
ident("08 squared", 12*a**4-(3*a-b)**2*(a**2+a*b+b**2) - (a-b)**2*(3*a**2+3*a*b-b**2))
close("08 da", sp.diff(a**2/sp.sqrt(a**2+a*b+b**2), a).subs({a:1,b:1}), sp.sqrt(3)/2)
close("08 eq", 3/np.sqrt(3), np.sqrt(3))
# 09 test bed
for n in [1,2,5,20]:
    k = np.arange(1, n+1); cvec = np.sqrt(k)-np.sqrt(k-1)
    # random admissible x: partial sums sqrt(k)+ nonneg increments of arbitrary sign pattern
    best = np.inf
    for _ in range(20000):
        Sk = np.sqrt(k) + np.abs(rng.standard_normal(n))*rng.uniform(0,2)
        xv = np.diff(np.concatenate([[0], Sk])); best = min(best, (xv**2).sum())
    true(f"09 n={n} sum x^2 >= sum c^2", best >= (cvec**2).sum()-1e-12)
    true(f"09 n={n} sum c^2 > H/4", (cvec**2).sum() > (1/k).sum()/4)
    true(f"09 n={n} c decreasing", np.all(np.diff(cvec) < 0) if n > 1 else True)
k = np.arange(1, 10**6+1); cvec = np.sqrt(k)-np.sqrt(k-1)
D = np.cumsum(cvec**2-1/(4*k)); true("09 sum(c^2-1/4k) bounded, so ratio -> 1/4", D[-1] < 1 and D[-1]-D[10**4] < 1e-4)
# 10
best = 0
for _ in range(1):
    V = -np.sort(-rng.uniform(0,3,(400000,3)),axis=1)
    ok = (V[:,0]<=3)&(V[:,0]+V[:,1]<=5)&(V.sum(1)<=6)
    best = (V[ok]**2).sum(1).max()
true("10 max <= 14", best <= 14+1e-12); close("10 eq", 9+4+1, 14)
# 11
for n in [1,3,6]:
    k = np.arange(1, n+1); T = k*(k+1)/2
    Sk = T - np.abs(rng.standard_normal((50000, n)))
    xv = np.diff(np.concatenate([np.zeros((50000,1)), Sk], 1), axis=1)
    true(f"11 n={n}", (xv/k).sum(1).max() <= n+1e-9); close(f"11 n={n} eq", (k/k).sum(), n)
# 12
for n in [1,2,4,7]:
    k = np.arange(1, n+1)
    L = np.abs(rng.standard_normal((50000, n)))*rng.uniform(0,1,(50000,1))
    la = np.diff(np.concatenate([np.zeros((50000,1)), L], 1), axis=1); av = np.exp(la)
    true(f"12 n={n}", (av/k).sum(1).min() >= (1/k).sum()-1e-12)
# 13 test bed
for n in [2,3,4,5,6,7]:
    Aa = -np.sort(-rng.exponential(1,(100000,n)),axis=1); sg = np.array([(-1)**j for j in range(n)])
    alt = (Aa*sg).sum(1)
    true(f"13 n={n} squares", ((Aa**2*sg).sum(1)-alt**2).min() >= -1e-9)
    true(f"13 n={n} cubes", ((Aa**3*sg).sum(1)-alt**3).min() >= -1e-9)
A5 = sp.symbols('a1:6'); n = 5
Tl = {n+1: 0}
for kk in range(n, 0, -1): Tl[kk] = A5[kk-1]-Tl[kk+1]
ident("13 identity n=5", sum((-1)**(kk+1)*A5[kk-1]**2 for kk in range(1,n+1)) - Tl[1]**2 - 2*sum(Tl[kk+1]*(A5[kk-1]-A5[kk]) for kk in range(1,n,2)))
A4 = sp.symbols('b1:5'); n = 4
Tl = {n+1: 0}
for kk in range(n, 0, -1): Tl[kk] = A4[kk-1]-Tl[kk+1]
ident("13 identity n=4", sum((-1)**(kk+1)*A4[kk-1]**2 for kk in range(1,n+1)) - Tl[1]**2 - 2*sum(Tl[kk+1]*(A4[kk-1]-A4[kk]) for kk in range(1,n,2)))
close("13 eq (3,1,1,0)", 9-1+1-0-(3-1+1-0)**2, 0); close("13 eq (3,2,2,0)", 9-4+4-(3-2+2)**2, 0)
true("13 (3,1,1,1) strict", 9-1+1-1 > (3-1+1-1)**2); true("13 (0,1,0) breaks", 0-1+0 < (0-1+0)**2)
A_, B_, D_ = [sp.Symbol(n, nonnegative=True) for n in 'ABD']
ident("13 cube step", (A_+D_)**3-A_**3-((B_+D_)**3-B_**3) - 3*D_*(A_-B_)*(A_+B_+D_))
# 14
Sn = lambda n: sum((-1)**(k+1)/k for k in range(1, n+1))
true("14 range n=2..200", all(0.5 <= Sn(n) < 1 for n in range(2, 201)))
close("14 n=2", Sn(2), 0.5); true("14 strict left n>=3", all(Sn(n) > 0.5 for n in range(3, 201)))
# 15
for xv in [0.01, 0.3, 1.0, 2.0, 3.1]:
    kk = np.arange(1, 3001); ps = np.cumsum(np.sin(kk*xv)/kk); B = np.cumsum(np.sin(kk*xv))
    true(f"15 x={xv}", np.abs(ps).max() <= 1/np.sin(xv/2)+1e-12 and np.abs(B).max() <= 1/np.sin(xv/2)+1e-9)
kk = sp.symbols('k', positive=True, integer=True)
true("15 closed form B_k", all(abs(sum(np.sin(j*0.7) for j in range(1, K+1)) - np.sin(K*0.35)*np.sin((K+1)*0.35)/np.sin(0.35)) < 1e-9 for K in range(1, 60)))
# 16 (new)
g16 = lambda a,b,c: a/np.sqrt(a*a+(b+c)**2)
chk("16 min 1", lambda a,b,c: g16(a,b,c)+g16(b,c,a)+g16(c,a,b)-1, X0)
chk("16 term", lambda a,b,c: g16(a,b,c)-a/(a+b+c), X0)
close("16 corner", g16(1.,0.,0.)+g16(0.,0.,1.)+g16(0.,1.,0.), 1)
close("16 centre", 3*g16(1,1,1), 3/np.sqrt(5)); true("16 centre not min", 3/np.sqrt(5) > 1)
close("16 derivative", sp.diff(t/sp.sqrt(t**2+4), t).subs(t,1), 4/(5*sp.sqrt(5)))
close("16 forced r", (4/(5*np.sqrt(5)))*9/(2*3/np.sqrt(5)), 6/5)
# 17
for n in [1,4,9]:
    k = np.arange(1, n+1); Sk = rng.uniform(-1, 1, (50000, n))
    xv = np.diff(np.concatenate([np.zeros((50000,1)), Sk], 1), axis=1)
    true(f"17 n={n}", np.abs((xv/k).sum(1)).max() <= 1+1e-12)
# 18 (new)
chk("18", lambda a,b,c: a**3/(b*(a+b))+b**3/(c*(b+c))+c**3/(a*(c+a))-(a+b+c)/2, X)
ident("18 tangent", 4*a**3-(5*a-3*b)*(a*b+b**2) - (a-b)**2*(4*a+3*b))
close("18 da", sp.diff(a**3/(b*(a+b)), a).subs({a:1,b:1}), R(5,4))
# 19 decoy
g19 = lambda a,b,c: a*a/((a+b)*(a+c))
chk("19", lambda a,b,c: g19(a,b,c)+g19(b,c,a)+g19(c,a,b)-0.75, X)
close("19 derivative", sp.diff(t**2/(t+1)**2, t).subs(t,1), R(1,4))
ft = 0.75*0.01**1.5/(0.01**1.5+2)
true("19 fudge fails at (0.01,1,1)", g19(0.01,1,1) < ft)
close("19 term value", g19(0.01,1,1), 9.8e-5, tol=1e-2); close("19 fudge value", ft, 3.7e-4, tol=2e-2)
pp, qq, rr = sp.symbols('p q r')
ident("19 pqr", sum(u**2*(v+w) for u,v,w in [(a,b,c),(b,c,a),(c,a,b)]) - ((a+b+c)*(a*b+b*c+c*a)-3*a*b*c))
ident("19 reduce", 4*(pp*qq-3*rr)-3*(pp*qq-rr) - (pp*qq-9*rr))
# 20
for n in [1,2,3,5]:
    Aa = -np.sort(-rng.exponential(1,(50000,n)),axis=1)
    L = np.abs(rng.standard_normal((50000, n)))*rng.uniform(0,1,(50000,1))
    lx = np.diff(np.concatenate([np.zeros((50000,1)), L], 1), axis=1); Bb = Aa*np.exp(lx)
    true(f"20 n={n}", (Bb.sum(1)-Aa.sum(1)).min() >= -1e-12)
chk("20 x-1>=ln x", lambda x,y,z: x-1-np.log(x), X)
# Olympiad problems
# o1 ISL 1995 A3
B3 = rng.uniform(2, 3, (N, 3)); B3[:N//5, 0] = 2; B3[N//5:N//4, 1] = 3; B3[N//4:N//3, 2] = 2
chk("o1 term bound", lambda a,b,c: (a+b-2) - (a*a+b*b-c*c)/(a+b-c), B3)
ident("o1 identity", (a+b-2)*(a+b-c)-(a**2+b**2-c**2) - (2*(a-2)*(b-2)+(c-2)*(c+4-a-b)))
for n in [3, 4, 7]:
    Xn = rng.uniform(2, 3, (N//4, n)); Y1 = np.roll(Xn, -1, 1); Y2 = np.roll(Xn, -2, 1)
    v = 2*Xn.sum(1)-2*n - ((Xn**2+Y1**2-Y2**2)/(Xn+Y1-Y2)).sum(1)
    true(f"o1 ISL1995A3 n={n}", v.min() >= -1e-9, f"min={v.min():.3e}")
close("o1 equality all 2", 2*3*2-2*3 - 3*(4+4-4)/(2+2-2), 0)
# o2 APMO 1999: random subadditive sequences, x_n = min(random a_n, min_{i+j=n} x_i + x_j)
okall = True; nsub = 0
for trial in range(400):
    nmax = 30; av = rng.normal(0, 3, nmax) + rng.uniform(-1, 1)*np.arange(1, nmax+1); xs = np.zeros(nmax)
    for k in range(nmax):
        xs[k] = min([av[k]] + [xs[i]+xs[k-1-i] for i in range(k)])
    sub = all(xs[i+j+1] <= xs[i]+xs[j]+1e-12 for i in range(nmax) for j in range(nmax) if i+j+1 < nmax)
    nsub += sub
    T = np.cumsum(xs/np.arange(1, nmax+1))
    okall &= bool(np.all(T >= xs-1e-9))
true("o2 APMO1999 on subadditive samples", okall and nsub == 400, f"{nsub} sequences")
ident("o2 swap identity n=5", sum(sum(sp.Symbol(f'x{j}')/j for j in range(1, k+1)) for k in range(1, 5))
      - (5*sum(sp.Symbol(f'x{j}')/j for j in range(1, 5)) - sum(sp.Symbol(f'x{j}') for j in range(1, 5))))
# o3 Russia 2000: sample x with sum x = sum x^13 by adjusting the last coordinate (bisection)
from scipy.optimize import brentq
good = 0; worst = np.inf
for trial in range(3000):
    n = int(rng.integers(2, 7)); xs = np.sort(rng.uniform(-1, 1, n-1))
    g = lambda u: (xs-xs**13).sum() + u - u**13
    lo = xs[-1] if n > 1 else -1
    try:
        u = brentq(g, lo+1e-12, 1-1e-12)
    except ValueError:
        continue
    xv = np.append(xs, u)
    if np.any(np.diff(xv) <= 0): continue
    ys = np.sort(rng.normal(0, 3, n))
    worst = min(worst, (xv*ys).sum() - (xv**13*ys).sum()); good += 1
true("o3 Russia2000 strict", worst > 0, f"{good} samples, min={worst:.3e}")
# o4 ISL 1997
worst = np.inf
for trial in range(20000):
    n = int(rng.integers(1, 9)); xs = np.sort(rng.exponential(1, n))[::-1]
    if trial % 4 == 0: m = int(rng.integers(1, n+1)); xs = np.r_[np.full(m, xs[0]), np.zeros(n-m)]
    u = np.sqrt(np.r_[xs, 0.0]); k = np.arange(1, n+1)
    worst = min(worst, (np.sqrt(k)*(u[:-1]-u[1:])).sum() - np.sqrt(xs.sum()))
true("o4 ISL1997 sqrt", worst >= -1e-9, f"min={worst:.3e}")
ident("o4 c_j^2+2c_j sqrt(j-1)=1", sp.expand((sp.sqrt(t)-sp.sqrt(t-1))**2 + 2*(sp.sqrt(t)-sp.sqrt(t-1))*sp.sqrt(t-1)) - 1)
finish()
