import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section 1.2 (AM-GM): split, pad, undetermined coefficients, minus trick, grouping.
a, b, c, x, y, z, p, q, C, t = sp.symbols('a b c x y z p q C t', positive=True)
P3 = pos3(); P2 = pos(2)
def one(): return np.exp(rng.uniform(-6, 6, (N, 1)))
def cyc3(f, a, b, c): return f(a, b, c) + f(b, c, a) + f(c, a, b)

# T01 x + y + 1/(x y^2) >= 2 sqrt2
chk("T01", lambda x, y: x + y + 1/(x*y*y) - 2*math.sqrt(2), P2)
close("T01 equality", (1/math.sqrt(2)) + math.sqrt(2) + 1/((1/math.sqrt(2))*2), 2*math.sqrt(2))
ident("T01 product of pieces", x*(y/2)**2/(x*y**2) - sp.Rational(1, 4))
close("T01 4*(1/4)^(1/4)", 4*0.25**0.25, 2*math.sqrt(2))

# T02 x^2/(x-1) >= 4 for x>1
X1 = 1 + one()
chk("T02", lambda x: x*x/(x - 1) - 4, X1)
ident("T02 substitution", ((t + 1)**2/t) - (t + 2 + 1/t))
close("T02 at x=2", 4/1, 4)

# T03 x^p + c x^{-q} min = (p+q) q^{-q/(p+q)} p^{-p/(p+q)} c^{p/(p+q)}
for (pp, qq, cc) in [(2, 1, 16), (1, 2, 4), (3, 2, 5), (0.5, 1.5, 2)]:
    m = (pp + qq) * qq**(-qq/(pp + qq)) * pp**(-pp/(pp + qq)) * cc**(pp/(pp + qq))
    x0 = (qq*cc/pp)**(1/(pp + qq))
    close(f"T03 value at x0 {pp,qq,cc}", x0**pp + cc*x0**(-qq), m)
    chk(f"T03 bound {pp,qq,cc}", lambda x, pp=pp, qq=qq, cc=cc, m=m: x**pp + cc*x**(-qq) - m, one())
close("T03 recovers Example amgm-split", 3 * 1 * 2**(-2/3) * 16**(2/3), 12)

# T04 sum a^5/b^2 >= sum a^3
chk("T04", lambda a, b, c: cyc3(lambda a, b, c: a**5/b**2 - a**3, a, b, c), P3)
chk("T04 pad", lambda a, b, c: 3*a**5/b**2 + 2*b**3 - 5*a**3, P3)
ident("T04 exponents", (a**5/b**2)**3*(b**3)**2 - a**15)

chk("T04 variation chain", lambda a, b, c: a**3 + b**3 + c**3 - (a*b*b + b*c*c + c*a*a), P3)
chk("T04 variation pad", lambda a, b, c: a**5/b**2 + 4*b**3 - 5*a*b*b, P3)
chk("T04 general k=2,m=3", lambda a, b, c: 2*a**5/b**3 + 3*b**2 - 5*a**2, P3)

# T05 sum a^3/(bc) >= a+b+c
chk("T05", lambda a, b, c: a**3/(b*c) + b**3/(c*a) + c**3/(a*b) - a - b - c, P3)

# T06 abc=1: sum a^3/((1+b)(1+c)) >= 3/4
N1 = norm_prod(pos3())
chk("T06", lambda a, b, c: cyc3(lambda a, b, c: a**3/((1 + b)*(1 + c)), a, b, c) - 0.75, N1)
chk("T06 pad", lambda a, b, c: a**3/((1 + b)*(1 + c)) + (1 + b)/8 + (1 + c)/8 - 0.75*a, P3)
close("T06 equality", 3*(1/4), 0.75)

# T07 ab+bc+ca=1: 3a^2+3b^2+c^2 >= 2
ident("T07 SOS", 3*a**2 + 3*b**2 + c**2 - 2*(a*b + b*c + c*a) - ((a - b)**2 + (2*a - c)**2/2 + (2*b - c)**2/2))
ident("T07 parameter root t=2", (2*t**2 - 13*t + 18).subs(t, 2))
ident("T07 2(3-t)=sqrt(2t) at t=2", 2*(3 - 2) - sp.sqrt(2*2))
chk("T07", lambda a, b, c: 3*a*a + 3*b*b + c*c - 2*(a*b + b*c + c*a), reals(3))
s5 = 1/math.sqrt(5)
close("T07 constraint at eq", s5*s5 + 2*s5*2*s5, 1)
close("T07 value", 3*s5**2*2 + 4*s5**2, 2)
# variation 10x^2+10y^2+z^2 >= 4(xy+yz+zx)
ident("T07 variation SOS", 10*a**2 + 10*b**2 + c**2 - 4*(a*b + b*c + c*a) - (2*(a - b)**2 + (4*a - c)**2/2 + (4*b - c)**2/2))
close("T07 variation value", 10/9*2 + 16/9, 4)

# T08 x+y=5: x^3 y^2 <= 108
XY = norm_sum(pos(2), 5)
chk("T08", lambda x, y: 108 - x**3*y**2, XY)
close("T08 at (3,2)", 27*4, 108)

# T09 sin t cos^2 t <= 2 sqrt3/9
T = np.linspace(1e-6, math.pi/2 - 1e-6, 400001)
close("T09 max", (np.sin(T)*np.cos(T)**2).max(), 2*math.sqrt(3)/9)
th = math.atan(1/math.sqrt(2))
close("T09 at tan=1/sqrt2", math.sin(th)*math.cos(th)**2, 2*math.sqrt(3)/9)
close("T09 uv^2 max", (1/3)*(2/3)**2, 4/27)

# T10 sum a^3/(a^2+b^2) >= (a+b+c)/2
chk("T10", lambda a, b, c: cyc3(lambda a, b, c: a**3/(a*a + b*b), a, b, c) - (a + b + c)/2, P3)
chk("T10 termwise", lambda a, b, c: a**3/(a*a + b*b) - (a - b/2), P3)

# T11 sum 1/(1+a^2) >= 3/2 under a+b+c=3
N3 = norm_sum(pos3(), 3)
chk("T11", lambda a, b, c: 1/(1 + a*a) + 1/(1 + b*b) + 1/(1 + c*c) - 1.5, N3)
chk("T11 termwise", lambda a, b, c: 1/(1 + a*a) - (1 - a/2), P3)

# T12 sum (a+1)/(b^2+1) >= 3 under a+b+c=3
chk("T12", lambda a, b, c: cyc3(lambda a, b, c: (a + 1)/(b*b + 1), a, b, c) - 3, N3)
chk("T12 termwise", lambda a, b, c: (a + 1)/(b*b + 1) - (a + 1 - (a*b + b)/2), P3)
chk("T12 q<=3", lambda a, b, c: 3 - (a*b + b*c + c*a), N3)

# T13 a+b+c+d=4: sum a/(1+b^2 c) >= 2
N4 = norm_sum(pos(4), 4)
def s13(a, b, c, d): return a/(1 + b*b*c) + b/(1 + c*c*d) + c/(1 + d*d*a) + d/(1 + a*a*b)
chk("T13", lambda a, b, c, d: s13(a, b, c, d) - 2, N4)
chk("T13 step1", lambda a, b, c, d: a/(1 + b*b*c) - (a - a*b*np.sqrt(c)/2), pos(4))
chk("T13 cyc ab <= 4", lambda a, b, c, d: 4 - (a*b + b*c + c*d + d*a), N4)
chk("T13 cyc abc <= 4", lambda a, b, c, d: 4 - (a*b*c + b*c*d + c*d*a + d*a*b), N4)
close("T13 equality", s13(1, 1, 1, 1), 2)

# T14 xyz(x+y+z)=1: (x+y)(y+z) >= 2
ident("T14 expansion", (x + y)*(y + z) - (y*(x + y + z) + x*z))
Q = pos3(); k14 = (Q.prod(1)*Q.sum(1))**0.25; Q = Q / k14[:, None]
chk("T14", lambda x, y, z: (x + y)*(y + z) - 2, Q)
y0 = math.sqrt(2) - 1
close("T14 constraint at eq", y0*(2 + y0), 1)
close("T14 value", (1 + y0)**2, 2)

ident("T14 variation", ((x + y)*(y + z)).subs(z, (1 - x*y)/(x + y)) - (y**2 + 1))

# T15 prod(2+a_i) >= 3^n with prod a_i = 1
for nn in (2, 3, 5):
    Y = norm_prod(pos(nn))
    chk(f"T15 n={nn}", lambda *v, nn=nn: np.prod([2 + w for w in v], axis=0)/3**nn - 1, Y)

# T16 sum x_i = 1: prod(1/x_i - 1) >= (n-1)^n
for nn in (2, 3, 4, 6):
    Y = norm_sum(pos(nn), 1)
    chk(f"T16 n={nn}", lambda *v, nn=nn: np.prod([1/w - 1 for w in v], axis=0)/(nn - 1)**nn - 1, Y)

# T17 decoy: x + 1/x on x>=2, min 5/2
X2 = 2 + one() - 1e-12
chk("T17", lambda x: x + 1/x - 2.5, X2)
true("T17 naive bound 2 not attained on x>=2", 2 + 1/2 > 2)
chk("T17 split", lambda x: x/4 + 1/x - 1, one())

# T18 x+y=2: x^3y^3(x^3+y^3) <= 2
P = sp.symbols('P', real=True)
ident("T18 reduction", 2 - P**3*(8 - 6*P) - 2*(3*P**4 - 4*P**3 + 1))
ident("T18 x^3+y^3", (x**3 + y**3) - ((x + y)**3 - 3*x*y*(x + y)))
ident("T18 factor", 3*P**4 - 4*P**3 + 1 - (P - 1)**2*(3*P**2 + 2*P + 1))
XY2 = norm_sum(pos(2), 2)
chk("T18", lambda x, y: 2 - x**3*y**3*(x**3 + y**3), XY2)

# T19 a+b+c=3: sum a^2/(a+b^2) >= 3/2
chk("T19", lambda a, b, c: cyc3(lambda a, b, c: a*a/(a + b*b), a, b, c) - 1.5, N3)
chk("T19 step", lambda a, b, c: a*a/(a + b*b) - (a - b*np.sqrt(a)/2), P3)
chk("T19 step2", lambda a, b, c: (b + a*b)/2 - b*np.sqrt(a), P3)

# T20 sum 1/(1+x_i) = 1 => prod x_i >= (n-1)^n
for nn in (2, 3, 5):
    Y = norm_sum(pos(nn), 1); Xs = 1/Y - 1
    chk(f"T20 n={nn}", lambda *v, nn=nn: np.prod(v, axis=0)/(nn - 1)**nn - 1, Xs)

# T21 a+b=1: a^a b^b + a^b b^a <= 1
A = rng.uniform(1e-9, 1 - 1e-9, 200000)
B = 1 - A
v = A**A*B**B + A**B*B**A
true("T21 sampled", v.max() <= 1 + 1e-12, f"max={v.max():.12f}")
close("T21 at 1/2", 2*0.5**0.5*0.5**0.5, 1)
chk("T21 wAMGM 1", lambda a: a*a + (1 - a)**2 - a**a*(1 - a)**(1 - a), A[:, None])
chk("T21 wAMGM 2", lambda a: 2*a*(1 - a) - a**(1 - a)*(1 - a)**a, A[:, None])


# ---- Olympiad problems ----
# O1 Canada 2014: telescoping and bound, n = 2..6
for nn in range(2, 7):
    Xn = norm_prod(pos(nn, N//4))
    def lhs14(*cols):
        Pk = np.ones_like(cols[0]); s = np.zeros_like(cols[0])
        for ak in cols:
            Pk = Pk*(1 + ak); s = s + ak/Pk
        return s
    def tele(*cols):
        Pk = np.ones_like(cols[0])
        for ak in cols: Pk = Pk*(1 + ak)
        return 1 - 1/Pk
    chk(f"O1 Canada2014 n={nn}", lambda *c: lhs14(*c) - (2**nn - 1)/2**nn, Xn)
    v = lhs14(*Xn.T) - tele(*Xn.T)
    true(f"O1 telescoping n={nn}", np.max(np.abs(v)) < 1e-9, f"{np.max(np.abs(v)):.1e}")
    close(f"O1 equality n={nn}", lhs14(*[np.array([1.0])]*nn)[0], (2**nn - 1)/2**nn)
# O2 Canada 2021: min n at a_k = 2^{k-1}
for nn in range(2, 7):
    Xn = norm_sum(pos(nn, N//4), 2**nn - 1)
    def f21(*cols):
        S = np.ones_like(cols[0]); s = np.zeros_like(cols[0])
        for ak in cols:
            s = s + ak/S; S = S + ak
        return s
    chk(f"O2 Canada2021 n={nn}", lambda *c: f21(*c) - nn, Xn)
    close(f"O2 minimiser n={nn}", f21(*[np.array([2.0**(k)]) for k in range(nn)])[0], nn)
# O3 APMO 1996: all n>=m up to 30
okA = True; eqU = []; eqL = []
for nn in range(1, 31):
    for mm in range(1, nn + 1):
        P = math.factorial(nn + mm)//math.factorial(nn - mm)
        U = (nn + 1)**mm*nn**mm; L = 2**mm*math.factorial(mm)
        okA &= (U >= P >= L)
        if U == P: eqU.append((nn, mm))
        if P == L: eqL.append((nn, mm))
true("O3 APMO1996 n<=30", okA)
true("O3 upper equality iff m=1", all(m == 1 for _, m in eqU) and len(eqU) == 30)
true("O3 lower equality iff n=m=1", eqL == [(1, 1)], str(eqL))
kk, n = sp.symbols('kk n')
ident("O3 pair identity", (n + kk)*(n + 1 - kk) - (n*(n + 1) - kk*(kk - 1)))
# O4 USAMO 2010: construction satisfies all constraints, product = prod(4k-1)
M = 2010
av = np.empty(M + 1)
for k in range(1, M//2 + 1):
    av[2*k] = math.sqrt(4*k); av[2*k - 1] = (4*k - 1)/math.sqrt(4*k)
idx = np.arange(1, M + 1); A1 = av[1:]
prodm = np.outer(A1, A1); summ = idx[:, None] + idx[None, :]
mask = ~np.eye(M, dtype=bool)
slack = (summ - prodm)[mask]
true("O4 USAMO2010 construction a_ia_j<=i+j", slack.min() >= -1e-9*4020, f"min slack {slack.min():.3e}")
logp = np.sum(np.log(A1)); logt = sum(math.log(4*k - 1) for k in range(1, 1006))
close("O4 product equals prod(4k-1) (logs)", logp, logt)
rr, mm_ = sp.symbols('rr mm_', positive=True)
ident("O4 odd-even factor", mm_ - 1 + mm_*rr**2 - (2*mm_ - 1)*rr - (rr - 1)*(mm_*rr - mm_ + 1))
ii, jj = sp.symbols('ii jj', positive=True)
ident("O4 odd-odd expansion", (ii + jj)**2 - (2*ii + 1/(2*ii + 2))*(2*jj + 1/(2*jj + 2)) - ((jj - ii)**2 - jj/(ii + 1) - ii/(jj + 1) - 1/(4*(ii + 1)*(jj + 1))))

finish()
