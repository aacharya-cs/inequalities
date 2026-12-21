import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
from sympy import divisor_count as dc, totient, divisor_sigma, primepi, binomial, factorint, primerange
from fractions import Fraction as F
import itertools
x, y = sp.symbols('x y', real=True)
M = 30000
D = [0]*(M+1); SG = [0]*(M+1); PH = list(range(M+1))
for d_ in range(1, M+1):
    for m in range(d_, M+1, d_): D[m] += 1; SG[m] += d_
for p in range(2, M+1):
    if PH[p] == p:
        for m in range(p, M+1, p): PH[m] -= PH[m]//p
# T01
r2 = math.sqrt(2); ok = True; mn = 1e9
for q in range(1, 20001):
    for p in (math.floor(q*r2), math.floor(q*r2)+1):
        v = abs(r2 - p/q)*3*q*q; mn = min(mn, v)
true("T01 |sqrt2-p/q| > 1/(3q^2), q<=20000", mn > 1, f"min ratio {mn:.5f}")
true("T01 small p<=0 and q=1 cases", math.sqrt(2) > 1/3 and 2 - r2 > 1/3 and 3 - 2*r2 > 0.17 and 0.17 > 1/12)
close("T01 17/12 example", abs(r2 - 17/12), 0.00245, 1e-2)
# T02
true("T02 (n+1)|(n^2+7)", [n for n in range(1, 100000) if (n*n+7) % (n+1) == 0] == [1, 3, 7])
# T03
n = np.arange(1, 10**6+1, dtype=np.float64)
fr = np.mod(n*r2, 1.0)
true("T03 {n sqrt2} > 1/(2 sqrt2 n)", (fr*2*r2*n > 1).all(), f"min {np.min(fr*2*r2*n):.6f}")
true("T03 n=5 example", abs((5*r2 - 7) - 0.0711) < 1e-4 and 50 - 49 == 1)
# T04
ok = True
for _ in range(20000):
    k = int(rng.integers(1, 8)); A = rng.choice(np.arange(1, 25), k, replace=False)
    ok &= int((A**3).sum()) >= int(A.sum())**2
    if int((A**3).sum()) == int(A.sum())**2: ok &= sorted(A.tolist()) == list(range(1, k+1))
true("T04 sum cubes >= square, equality iff 1..n", ok)
# T05
sols = sorted({(a, b, c) for a in range(1, 10) for b in range(a, 100) for c in range(b, 3000) if (a+1)*(b+1)*(c+1) == 2*a*b*c})
true("T05 five triples", sols == [(2,4,15),(2,5,9),(2,6,7),(3,3,8),(3,4,5)], str(sols))
true("T05 (5/4)^3<2", F(125, 64) < 2)
true("T05 negative family", all((1+F(1,a))*(1+F(1,-a-1)) == 1 for a in range(1, 50)))
# T06
fs = [math.factorial(i) for i in range(1, 12)]
true("T06 a!+b!=c!", [(a+1, b+1, c+1) for a in range(11) for b in range(a, 11) for c in range(11) if fs[a]+fs[b] == fs[c]] == [(1, 1, 2)])
# T07
true("T07 abc=2(a+b+c)", [(a, b, c) for a in range(1, 40) for b in range(a, 40) for c in range(b, 200) if a*b*c == 2*(a+b+c)] == [(1,3,8),(1,4,5),(2,2,4)])
# T08
ok = True; cnt = 0
for a in range(1, 1500):
    for b in range(1, a+1):
        if (a*a+b*b) % (a*b+1) == 0:
            k = (a*a+b*b)//(a*b+1); ok &= math.isqrt(k)**2 == k; cnt += 1
true("T08 IMO 1988 brute force a,b<1500", ok, f"{cnt} pairs")
true("T08 examples", (64+4)//17 == 4 and (900+64) % 241 == 0 and (900+64)//241 == 4)
# T09
rat = [F(D[m]**2, m) for m in range(1, M+1)]
true("T09 d(n)^2 <= 3n, equality only 12", max(rat) == 3 and [m for m in range(1, M+1) if D[m]**2 == 3*m] == [12])
rat3 = [F(D[m]**3, m) for m in range(1, M+1)]
true("T09 d^3 <= 1536/35 n, equality only 2520", max(rat3) == F(1536, 35) and [m for m in range(1, M+1) if 35*D[m]**3 == 1536*m] == [2520])
true("T09 p>=5 factors <= 4/5", all(F((e+1)**2, 5**e) <= F(4, 5) for e in range(1, 30)))
# T10
comp = [m for m in range(4, M+1) if PH[m] != m-1]
true("T10 phi <= n - sqrt n", all(PH[m] <= m - math.sqrt(m) + 1e-9 for m in comp))
eq = [m for m in comp if PH[m]**2 == (m - math.isqrt(m))**2 and math.isqrt(m)**2 == m]
true("T10 equality iff p^2", eq == [p*p for p in primerange(2, int(M**.5)+1)])
# T11
true("T11 n^2/2 < phi sigma <= n^2", all(2*PH[m]*SG[m] > m*m and PH[m]*SG[m] <= m*m for m in range(1, M+1)))
true("T11 equality only n=1", [m for m in range(1, M+1) if PH[m]*SG[m] == m*m] == [1])
ident("T11 prime-power identity", sp.simplify(sp.Symbol('p')**(sp.Symbol('e')-1)*(sp.Symbol('p')-1)*(sp.Symbol('p')**(sp.Symbol('e')+1)-1)/(sp.Symbol('p')-1) - sp.Symbol('p')**(2*sp.Symbol('e'))*(1-sp.Symbol('p')**(-sp.Symbol('e')-1))))
# T12
true("T12 d(n)^2=n", [m for m in range(1, M+1) if D[m]**2 == m] == [1, 9])
# T13
ok = True
for nn in range(1, 400):
    N = math.comb(2*nn, nn)
    for p, e in factorint(N).items(): ok &= p**e <= 2*nn
    ok &= N <= (2*nn)**int(primepi(2*nn))
    ok &= primepi(2*nn) >= (nn*math.log(4) - math.log(2*math.sqrt(nn)))/math.log(2*nn)
true("T13 cap, N<=(2n)^pi(2n), pi bound", ok)
close("T13 n=10 value", (10*math.log(4) - math.log(2*math.sqrt(10)))/math.log(20), 4.0118, 1e-3)
true("T13 N | lcm(1..2n)", all(math.lcm(*range(1, 2*nn+1)) % math.comb(2*nn, nn) == 0 for nn in range(1, 200)))
# T14
def vp(m, p):
    c = 0
    while m % p == 0: m //= p; c += 1
    return c
def vfact(n, p):
    s, q = 0, p
    while q <= n: s += n//q; q *= p
    return s
true("T14 v_p(n!) < n/(p-1)", all(vfact(n, p) < F(n, p-1) for n in range(1, 3000) for p in [2, 3, 5, 7, 11]))
true("T14 v2(n!) = n - s2(n)", all(vfact(n, 2) == n - bin(n).count('1') for n in range(1, 5000)))
true("T14 v2 = n-1 iff power of 2", [n for n in range(1, 5000) if vfact(n, 2) == n-1] == [2**j for j in range(13)])
# T15
ok = True
for nn in range(3, 600):
    N = math.comb(2*nn, nn)
    for p in primerange(nn+1, 2*nn+1): ok &= N % p == 0
    for p in primerange(2, nn+1):
        if 3*p > 2*nn: ok &= N % p != 0
true("T15 Erdos step", ok)
# T16
true("T16 IMO 1972 integrality", all((math.factorial(2*m)*math.factorial(2*n_)) % (math.factorial(m)*math.factorial(n_)*math.factorial(m+n_)) == 0 for m in range(0, 70) for n_ in range(0, 70)))
A2 = rng.uniform(0, 50, (200000, 2))
chk("T16 floor inequality", lambda u, v: np.floor(2*u)+np.floor(2*v) - np.floor(u) - np.floor(v) - np.floor(u+v), A2)
# T17
ok = True; eqs = []
for a in range(1, 15):
    for b in range(a+1, 20):
        for c in range(b+1, 25):
            d = b + c - a
            if d > c:
                ok &= a*d <= b*c - 2
                if a*d == b*c - 2: eqs.append((b-a, c-a, d-a))
true("T17 ad <= bc-2", ok and set(eqs) == {(1, 2, 3)})
# T18
best = {0: 1}
for s in range(1, 30): best[s] = max([s] + [best[s-i]*i for i in range(1, s)])
true("T18 max product 29", best[29] == 39366 == 3**9*2)
true("T18 decoy numbers", (29/11)**11 > 2.9**10 and 3**7*2**4 == 34992 and 7*3 + 4*2 == 29)
# T19
true("T19 sigma+phi >= 2n", all(SG[m] + PH[m] >= 2*m for m in range(1, M+1)))
true("T19 equality iff 1 or prime", [m for m in range(1, M+1) if SG[m]+PH[m] == 2*m] == [1] + list(primerange(2, M+1)))
# T20
true("T20 pi(N) >= log2(N)/2", all(2**int(primepi(N)) >= math.sqrt(N) for N in range(1, 5000)) and all(2**int(primepi(N)) > math.sqrt(N) for N in range(2, 5000)))
# T21
true("T21 phi=d", [m for m in range(1, M+1) if PH[m] == D[m]] == [1, 3, 8, 10, 18, 24, 30])
finish()
