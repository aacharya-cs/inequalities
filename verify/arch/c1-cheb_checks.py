import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section c1-cheb (Chebyshev's inequality)
a, b, c, p, t, x = sp.symbols('a b c p t x', positive=True)
P = pos3(); a_, b_, c_ = P.T

# ---- T01: sum x_i^k/(S-x_i) >= n^{2-k} S^{k-1}/(n-1), k >= 1
for n in (2, 3, 4, 6):
    X = pos(n, 60000); S = X.sum(1, keepdims=True)
    for k in (1, 1.5, 2, 3, 5):
        chk(f"T01 n={n} k={k}", lambda *cols, n=n, k=k: (lambda Y: ((Y**k/(Y.sum(1,keepdims=True)-Y)).sum(1)
            - n**(2-k)*Y.sum(1)**(k-1)/(n-1)) / (n**(2-k)*Y.sum(1)**(k-1)/(n-1)))(np.column_stack(cols)), X)
    for k in (1, 2, 3.5):
        xe = np.full(n, 0.7); Se = xe.sum()
        close(f"T01 equality n={n} k={k}", (xe**k/(Se-xe)).sum(), n**(2-k)*Se**(k-1)/(n-1))
# breaks for 0<k<1: n=5, k=1/2, x=(1,1,1,1,1/100)
xx = np.array([1, 1, 1, 1, 0.01]); S = xx.sum(); k = 0.5
true("T01 fails n=5,k=1/2 at (1,1,1,1,0.01)", (xx**k/(S-xx)).sum() < 5**1.5*S**(-0.5)/4,
     f"{(xx**k/(S-xx)).sum():.5f} < {5**1.5*S**(-0.5)/4:.5f}")

# ---- T02: sum a^3/(b+c) >= (a^2+b^2+c^2)/2
chk("T02", lambda a,b,c: a**3/(b+c)+b**3/(c+a)+c**3/(a+b)-(a*a+b*b+c*c)/2, P)
# ---- T03: a^2+b^2+c^2=3: sum a^3/(b^2+c^2) >= 3/2
Y3 = norm_sq(pos3(), 3)
chk("T03", lambda a,b,c: a**3/(b*b+c*c)+b**3/(c*c+a*a)+c**3/(a*a+b*b)-1.5, Y3)
chk("T03 power mean sum a^3 >= 3", lambda a,b,c: a**3+b**3+c**3-3, Y3)
# ---- T04: sum a^3/(b^2+bc+c^2) >= (a+b+c)/3, with the hidden order
chk("T04", lambda a,b,c: a**3/(b*b+b*c+c*c)+b**3/(c*c+c*a+a*a)+c**3/(a*a+a*b+b*b)-(a+b+c)/3, P)
ident("T04 D_b - D_a", (c**2+c*a+a**2)-(b**2+b*c+c**2)-(a-b)*(a+b+c))
ident("T04 D_c - D_b", (a**2+a*b+b**2)-(c**2+c*a+a**2)-(b-c)*(a+b+c))
sym = a*a*b+a*a*c+b*b*a+b*b*c+c*c*a+c*c*b
ident("T04 expansion", (a+b+c)*(2*(a*a+b*b+c*c)+a*b+b*c+c*a)-(2*(a**3+b**3+c**3)+3*sym+3*a*b*c))
chk("T04 final 7 sum a^3 >= 3 sym + 3abc", lambda a,b,c: 7*(a**3+b**3+c**3)-3*(a*a*b+a*a*c+b*b*a+b*b*c+c*c*a+c*c*b)-3*a*b*c, P)
chk("T04 Chebyshev reduction", lambda a,b,c: 3*(a**3+b**3+c**3)/(2*(a*a+b*b+c*c)+a*b+b*c+c*a)-(a+b+c)/3, P)

# ---- T05: prod x_i = 1, r >= s >= 0: sum x^r >= sum x^s
for n in (2, 3, 5):
    X = norm_prod(pos(n, 60000))
    for (r, s) in ((1, 0), (2, 1), (3, 2), (2.5, 0.5), (5, 3), (1, 0.3)):
        chk(f"T05 n={n} r={r} s={s}", lambda *cols, r=r, s=s: (lambda Y: (Y**r).sum(1)-(Y**s).sum(1))(np.column_stack(cols)), X)
xx = np.array([0.25, 2, 2])
true("T05 breaks s<0<r: x=(1/4,2,2), sum x < sum 1/x", xx.prod() == 1 and xx.sum() < (1/xx).sum(), f"{xx.sum()} < {(1/xx).sum()}")
# ---- T06: ab+bc+ca=3 => a^3+b^3+c^3 >= a+b+c
Y = P * np.sqrt(3/(a_*b_+b_*c_+c_*a_))[:, None]
chk("T06", lambda a,b,c: a**3+b**3+c**3-(a+b+c), Y)
# ---- T07: 1/a+1/b+1/c=3 => a^2+b^2+c^2 >= a+b+c
Y = P * ((1/a_+1/b_+1/c_)/3)[:, None]
chk("T07 constraint", lambda a,b,c: -abs(1/a+1/b+1/c-3), Y, tol=1e-7)
chk("T07", lambda a,b,c: a*a+b*b+c*c-(a+b+c), Y)
Q = norm_prod(pos3())
# ---- T08: u+v+w=0 => sum e^{3u} >= sum e^u ; sum e^u >= sum e^{-u} is false
U = reals(3, s=4); U = U - U.mean(1, keepdims=True)
chk("T08 exp form", lambda u,v,w: np.exp(3*u)+np.exp(3*v)+np.exp(3*w)-(np.exp(u)+np.exp(v)+np.exp(w)), U)
chk("T08 product form", lambda a,b,c: a**3+b**3+c**3-(a+b+c), Q)
chk("T08 Chebyshev step", lambda a,b,c: 3*(a**3+b**3+c**3)-(a+b+c)*(a*a+b*b+c*c), P)
chk("T08 sum x^2 >= 3", lambda a,b,c: a*a+b*b+c*c-3, Q)
uu = np.array([-2*math.log(2), math.log(2), math.log(2)])
close("T08 counterexample point sums to 0", uu.sum(), 0)
true("T08 decoy fails", np.exp(uu).sum() < np.exp(-uu).sum(), f"{np.exp(uu).sum()} vs {np.exp(-uu).sum()}")
close("T08 decoy values", np.exp(uu).sum(), 4.25); close("T08 decoy values 2", np.exp(-uu).sum(), 5)

# ---- T09: triangle: a cosA + b cosB + c cosC <= (a+b+c)/2 ; sum cos <= 3/2
T = triangles(); A_ = T[:, 0]; B_ = T[:, 1]; C_ = T[:, 2]
def cosines(a, b, c):
    return (b*b+c*c-a*a)/(2*b*c), (c*c+a*a-b*b)/(2*c*a), (a*a+b*b-c*c)/(2*a*b)
chk("T09", lambda a,b,c: (a+b+c)/2-sum(s*cs for s, cs in zip((a,b,c), cosines(a,b,c))), T)
chk("T09 sum cos <= 3/2", lambda a,b,c: 1.5-sum(cosines(a,b,c)), T)
Ang = triangle_angles();
chk("T09 cosA+cosB <= 2 sin(C/2)", lambda A,B,C: 2*np.sin(C/2)-np.cos(A)-np.cos(B), Ang)
ident("T09 3/2 - 2(s-1/2)^2 = 2s+1-2s^2", sp.Rational(3,2)-2*(t-sp.Rational(1,2))**2-(2*t+1-2*t**2))
# Euler from T09: sum a cos A = 2*Area/R
def area(a,b,c):
    s=(a+b+c)/2; return np.sqrt(np.maximum(s*(s-a)*(s-b)*(s-c),0))
chk("T09 sum a cosA = 2Delta/R (two-sided)", lambda a,b,c: -abs(sum(s*cs for s, cs in zip((a,b,c), cosines(a,b,c)))
    - 2*area(a,b,c)/(a*b*c/(4*area(a,b,c)))) / (a+b+c), T, tol=1e-7)
# ---- T10: (sum x^3)(sum 1/x) >= n sum x^2
for n in (2, 3, 5):
    X = pos(n, 60000)
    chk(f"T10 n={n}", lambda *cols, n=n: (lambda Y: (Y**3).sum(1)*(1/Y).sum(1)-n*(Y**2).sum(1))(np.column_stack(cols)), X)
# ---- T11: A/a+B/b+C/c <= (pi/3)(1/a+1/b+1/c)
def angles(a,b,c):
    return tuple(np.arccos(np.clip(v, -1, 1)) for v in cosines(a,b,c))
chk("T11", lambda a,b,c: (math.pi/3)*(1/a+1/b+1/c)-sum(An/s for An, s in zip(angles(a,b,c),(a,b,c))), T)

# ---- T12 prefix averages / T13 sum k a_k <= (n+1)/2 sum a_k / T15 harmonic weights (decreasing a)
ok12 = ok13 = ok15 = True
for trial in range(3000):
    n = int(rng.integers(2, 12)); av = np.sort(rng.normal(size=n))[::-1]
    for k in range(1, n+1): ok12 &= av[:k].mean() >= av.mean() - 1e-12
    av = np.abs(av)[np.argsort(-np.abs(av))]
    kk = np.arange(1, n+1)
    ok13 &= (kk*av).sum() <= (n+1)/2*av.sum() + 1e-12
    ok15 &= (av/kk).sum() >= (1/kk).sum()/n*av.sum() - 1e-12
true("T12 prefix average >= total average", ok12)
true("T13 sum k a_k <= (n+1)/2 sum a_k", ok13)
true("T15 sum a_k/k >= H_n/n sum a_k", ok15)
# ---- T14 weighted moments
ok14 = True
for trial in range(5000):
    n = int(rng.integers(1, 8)); pv = rng.exponential(1, n); pv /= pv.sum(); xv = rng.exponential(1, n)*rng.uniform(0, 5)
    m1, m2, m3 = (pv*xv).sum(), (pv*xv**2).sum(), (pv*xv**3).sum()
    ok14 &= m3 >= m1*m2 - 1e-12*max(1, m3) and m1*m2 >= m1**3 - 1e-12*max(1, m3)
true("T14 E X^3 >= E X E X^2 >= (E X)^3", ok14)

# ---- T16: a+b+c=3: sum a^3(b+c) <= 2 sum a^3
Y = norm_sum(pos3(), 3)
chk("T16", lambda a,b,c: 2*(a**3+b**3+c**3)-(a**3*(b+c)+b**3*(c+a)+c**3*(a+b)), Y)
# ---- T17 decoy: a^2+b^2+c^2=3: sum a/(b^2+c^2) >= 3/2 ; Chebyshev reduction a+b+c >= 3 false
chk("T17", lambda a,b,c: a/(b*b+c*c)+b/(c*c+a*a)+c/(a*a+b*b)-1.5, Y3)
chk("T17 Chebyshev step valid: sum >= (a+b+c)/2", lambda a,b,c: a/(b*b+c*c)+b/(c*c+a*a)+c/(a*a+b*b)-(a+b+c)/2, Y3)
ident("T17 tangent factorisation", 2-a*(3-a**2)-(a-1)**2*(a+2))
av, bv, cv = math.sqrt(1.5), math.sqrt(1.5), 1e-9
true("T17 reduction fails at (sqrt1.5, sqrt1.5, 0+)", (av+bv+cv)/2 < 1.5 and abs((av+bv+cv)/2-1.2247) < 1e-3, f"{(av+bv+cv)/2:.4f}")
close("T17 original value there", av/(bv*bv+cv*cv)+bv/(cv*cv+av*av)+cv/(av*av+bv*bv), 2*math.sqrt(1.5)/1.5)
# ---- T18: triangle sum a^2/(b+c-a) >= a+b+c ; sum a/(b+c-a) >= 3
chk("T18", lambda a,b,c: a*a/(b+c-a)+b*b/(c+a-b)+c*c/(a+b-c)-(a+b+c), T)
chk("T18 step", lambda a,b,c: a/(b+c-a)+b/(c+a-b)+c/(a+b-c)-3, T)
# ---- T19: A cosA + B cosB + C cosC <= pi/2
chk("T19", lambda A,B,C: math.pi/2-(A*np.cos(A)+B*np.cos(B)+C*np.cos(C)), Ang)
close("T19 equilateral", 3*(math.pi/3)*0.5, math.pi/2)
# ---- Olympiad problems
# O1 Australia 1993: sum x/(s-x) >= n/(n-1), sum (s-x)/x >= n(n-1)
for n in (2, 3, 4, 7):
    Xn = pos(n, 40000)
    chk(f"O1a n={n}", lambda *c, n=n: (lambda Y: (Y/(Y.sum(1,keepdims=True)-Y)).sum(1) - n/(n-1))(np.column_stack(c)), Xn)
    chk(f"O1b n={n}", lambda *c, n=n: (lambda Y: ((Y.sum(1,keepdims=True)-Y)/Y).sum(1) - n*(n-1))(np.column_stack(c)), Xn)
chk("O1b Chebyshev step (both factors decrease)", lambda a,b,c: (lambda Y: ((Y.sum(1,keepdims=True)-Y)/Y).sum(1)
    - ((Y.sum(1,keepdims=True)-Y).sum(1)*(1/Y).sum(1))/3)(np.column_stack((a,b,c))), P)
# O3 Turkey TST 1997: sum x^2 = 1 => sum x^5/(S-x) >= 1/(n(n-1)), equality at x_i = 1/sqrt(n)
for n in (2, 3, 4, 6):
    Xn = norm_sq(pos(n, 40000), 1.0)
    chk(f"O3 n={n}", lambda *c, n=n: (lambda Y: (Y**5/(Y.sum(1,keepdims=True)-Y)).sum(1) - 1/(n*(n-1)))(np.column_stack(c)), Xn)
    e = np.full((1, n), 1/math.sqrt(n))
    close(f"O3 equality n={n}", float((e**5/(e.sum(1,keepdims=True)-e)).sum()), 1/(n*(n-1)))
    chk(f"O3 power-mean step n={n}", lambda *c, n=n: (lambda Y: (Y**5).sum(1) - n**-1.5)(np.column_stack(c)), Xn)
# O4 Canada 1998: O/(n+1) > E/n for n > 1, equality n = 1
from fractions import Fraction as Fr
for n in range(1, 60):
    O = sum(Fr(1, 2*k-1) for k in range(1, n+1)); E = sum(Fr(1, 2*k) for k in range(1, n+1))
    true(f"O4 n={n}", (O/(n+1) > E/n) if n > 1 else (O/(n+1) == E/n))
    w = [Fr(1, 2*k*(2*k-1)) for k in range(1, n+1)]
    true(f"O4 reversed Chebyshev n={n}", sum((2*k-1)*w[k-1] for k in range(1, n+1)) <= n*sum(w) and E == sum((2*k-1)*w[k-1] for k in range(1, n+1)))
finish()
