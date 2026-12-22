import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section c1-holder (Hoelder, Minkowski, Young)
a, b, c, x, y, lam = sp.symbols('a b c x y lambda', positive=True)
P = pos3()

# ---- T01: sum a^3/(2a+b)^2 >= (a+b+c)/9
chk("T01", lambda a,b,c: a**3/(2*a+b)**2+b**3/(2*b+c)**2+c**3/(2*c+a)**2-(a+b+c)/9, P)
for k in (1, 3, 4):
    chk(f"T01 variation k={k}", lambda a,b,c, k=k: a**(k+1)/(2*a+b)**k+b**(k+1)/(2*b+c)**k+c**(k+1)/(2*c+a)**k-(a+b+c)/3**k, P)
# ---- T02: x+y=1: 1/x^2 + 8/y^2 >= 27, equality (1/3,2/3)
X2 = norm_sum(pos(2), 1)
chk("T02", lambda x,y: 1/x**2+8/y**2-27, X2)
close("T02 equality value", 1/(1/3)**2+8/(2/3)**2, 27)
# ---- T03: sum a^3/((a+b)(a+c)) >= (a+b+c)/4
chk("T03", lambda a,b,c: a**3/((a+b)*(a+c))+b**3/((b+c)*(b+a))+c**3/((c+a)*(c+b))-(a+b+c)/4, P)
# ---- T04: x^2+y^2+z^2=3: 1/x+1/y+1/z >= 3
Y = norm_sq(pos3(), 3)
chk("T04", lambda a,b,c: 1/a+1/b+1/c-3, Y)

# ---- T05: lambda >= 1/4: sum a/sqrt(b^2+lam bc+c^2) >= 3/sqrt(2+lam); fails for lam < 1/4
def S5(a,b,c,L): return a/np.sqrt(b*b+L*b*c+c*c)+b/np.sqrt(c*c+L*c*a+a*a)+c/np.sqrt(a*a+L*a*b+b*b)
SYM = lambda a,b,c: a*a*b+a*a*c+b*b*a+b*b*c+c*c*a+c*c*b
for L in (0.25, 0.4, 0.7, 1, 2, 8, 50):
    chk(f"T05 lambda={L}", lambda a,b,c, L=L: S5(a,b,c,L)-3/np.sqrt(2+L), P)
    chk(f"T05 polynomial lambda={L}", lambda a,b,c, L=L: ((2+L)*(a+b+c)**3-9*(SYM(a,b,c)+3*L*a*b*c))/(a+b+c)**3, P)
sy = a*a*b+a*a*c+b*b*a+b*b*c+c*c*a+c*c*b
ident("T05 partner sum", a*(b*b+lam*b*c+c*c)+b*(c*c+lam*c*a+a*a)+c*(a*a+lam*a*b+b*b)-(sy+3*lam*a*b*c))
ident("T05 polynomial expansion", (2+lam)*(a+b+c)**3-9*(sy+3*lam*a*b*c)
      - ((2+lam)*(a**3+b**3+c**3)+3*(lam-1)*sy-(21*lam-12)*a*b*c))
ident("T05 lambda>=1 decomposition", ((2+lam)*(a**3+b**3+c**3)+3*(lam-1)*sy-(21*lam-12)*a*b*c)
      - (3*(lam-1)*(sy-6*a*b*c)+(2+lam)*(a**3+b**3+c**3-3*a*b*c)))
ident("T05 Schur substitution", ((2+lam)*(a**3+b**3+c**3)+3*(lam-1)*(a**3+b**3+c**3+3*a*b*c)-(21*lam-12)*a*b*c)
      - (4*lam-1)*(a**3+b**3+c**3-3*a*b*c))
chk("T05 Schur", lambda a,b,c: a**3+b**3+c**3+3*a*b*c-SYM(a,b,c), P)
for L in (0, 0.1, 0.2, 0.24):
    true(f"T05 fails lambda={L} at (1,1,1e-6)", S5(1, 1, 1e-6, L) < 3/np.sqrt(2+L), f"{S5(1,1,1e-6,L):.5f} < {3/np.sqrt(2+L):.5f}")
# ---- T06: a+b+c=3: sum a/sqrt(a+2b) >= sqrt(3)
Y = norm_sum(pos3(), 3)
chk("T06", lambda a,b,c: a/np.sqrt(a+2*b)+b/np.sqrt(b+2*c)+c/np.sqrt(c+2*a)-np.sqrt(3), Y)
ident("T06 partner sum is a square", a*(a+2*b)+b*(b+2*c)+c*(c+2*a)-(a+b+c)**2)
# ---- T07: sum a^2/sqrt(a^4+8b^2c^2) >= 1
chk("T07", lambda a,b,c: a*a/np.sqrt(a**4+8*b*b*c*c)+b*b/np.sqrt(b**4+8*c*c*a*a)+c*c/np.sqrt(c**4+8*a*a*b*b)-1, P)

# ---- T08: min sqrt(x^2-2x+2)+sqrt(x^2-6x+13) = sqrt(13) at x=5/3
f8 = lambda x: np.sqrt(x*x-2*x+2)+np.sqrt(x*x-6*x+13)
xs = np.linspace(-20, 20, 400001)
close("T08 minimum value", f8(xs).min(), math.sqrt(13), tol=1e-8)
close("T08 at x=5/3", f8(5/3), math.sqrt(13))
chk("T08 >= sqrt13", lambda x: f8(x)-math.sqrt(13), reals(1))
ident("T08 completed squares", (x*x-2*x+2)-((x-1)**2+1)+(x*x-6*x+13)-((x-3)**2+4))
# ---- T09: sqrt(x^2+x+1)+sqrt(x^2-x+1) >= 2 ; |difference| < 1
chk("T09", lambda x: np.sqrt(x*x+x+1)+np.sqrt(x*x-x+1)-2, reals(1, s=50))
chk("T09 variation |diff| < 1", lambda x: 1-np.abs(np.sqrt(x*x+x+1)-np.sqrt(x*x-x+1)), reals(1, s=50), tol=0)
close("T09 equality x=0", np.sqrt(0+0+1)+np.sqrt(0-0+1), 2)
# ---- T10: sum sqrt(a^2+ab+b^2) >= sqrt3 (a+b+c)
chk("T10", lambda a,b,c: np.sqrt(a*a+a*b+b*b)+np.sqrt(b*b+b*c+c*c)+np.sqrt(c*c+c*a+a*a)-np.sqrt(3)*(a+b+c), P)
ident("T10 decomposition", a*a+a*b+b*b-((a+b/2)**2+(sp.sqrt(3)*b/2)**2))
# ---- T11: square corners >= 2 sqrt2, equality at centre
def f11(x, y): return np.sqrt(x*x+y*y)+np.sqrt((1-x)**2+y*y)+np.sqrt((1-x)**2+(1-y)**2)+np.sqrt(x*x+(1-y)**2)
chk("T11", lambda x,y: f11(x,y)-2*np.sqrt(2), reals(2, s=5))
close("T11 at centre", f11(0.5, 0.5), 2*math.sqrt(2))

# ---- T12: best C with xy^2 <= x^3 + C y^3 is 2/(3 sqrt3)
C12 = 2/(3*math.sqrt(3))
chk("T12 with C", lambda x,y: x**3+C12*y**3-x*y*y, np.abs(reals(2)))
g = lambda u: u - u**3    # y=1
us = np.linspace(0, 2, 200001)
close("T12 best constant = max(x - x^3)", g(us).max(), C12, tol=1e-9)
close("T12 Young form: eps^3/3 = 1 gives (2/3) eps^{-3/2}", (2/3)*(3**(1/3))**(-1.5), C12)
for (al, be) in ((1, 2), (2, 1), (1, 1), (3, 2), (0.5, 1.5)):
    us2 = np.linspace(0, 3, 300001)
    close(f"T12 general best constant al={al} be={be}", (us2**al-us2**(al+be)).max(), be/(al+be)*(al/(al+be))**(al/be), tol=1e-7)
tt = 1e-6
true("T12 different degrees: x=t^(4/3), y=t beats any C (C=100)", tt**(4/3)*tt**2 > tt**4+100*tt**4)
# ---- T13: x^3 y <= (3x^4+y^4)/4 ; sum a^3 b <= sum a^4
chk("T13 Young", lambda x,y: (3*x**4+y**4)/4-x**3*y, np.abs(reals(2)))
chk("T13 cyclic", lambda a,b,c: a**4+b**4+c**4-(a**3*b+b**3*c+c**3*a), P)
# ---- T14: x^3+y^3+z^3=3 => x^2y+y^2z+z^2x <= 3
Y = nonneg3(); Y = Y * np.cbrt(3/(Y**3).sum(1))[:, None]
chk("T14", lambda x,y,z: 3-(x*x*y+y*y*z+z*z*x), Y)
chk("T14 Young step", lambda x,y: 2*x**3/3+y**3/3-x*x*y, np.abs(reals(2)))
# ---- T15: ab <= e^b - 1 - b + (1+a)ln(1+a) - a for a,b >= 0, equality iff a = e^b - 1
chk("T15", lambda a,b: np.exp(b)-1-b+(1+a)*np.log1p(a)-a-a*b, np.abs(reals(2, s=6)))
bb = 0.7; aa = math.exp(bb)-1
close("T15 equality a=e^b-1", aa*bb, math.exp(bb)-1-bb+(1+aa)*math.log(1+aa)-aa)
ident("T15 integrals", sp.integrate(sp.exp(y)-1, (y, 0, b))-(sp.exp(b)-1-b))
ident("T15 integral of log", sp.simplify(sp.integrate(sp.log(1+y), (y, 0, a))-((1+a)*sp.log(1+a)-a)))

# ---- T16 decoy: min over x>=3 of sqrt(x^2+4)+sqrt((3-x)^2+1) is sqrt13+1 at x=3; Minkowski bound 3sqrt2 at x=2 only
f16 = lambda x: np.sqrt(x*x+4)+np.sqrt((3-x)**2+1)
xs16 = np.linspace(3, 200, 2000001)
close("T16 minimum on x>=3", f16(xs16).min(), math.sqrt(13)+1, tol=1e-9)
true("T16 minimiser is x=3", xs16[f16(xs16).argmin()] == 3.0)
close("T16 global minimum 3sqrt2 at x=2", f16(2.0), 3*math.sqrt(2))
chk("T16 Minkowski bound", lambda x: f16(x)-3*math.sqrt(2), reals(1, s=50))
# ---- T17: prod (a^4+3) >= (a+b+c+d)^4
X4 = pos(4)
chk("T17", lambda a,b,c,d: (a**4+3)*(b**4+3)*(c**4+3)*(d**4+3)-(a+b+c+d)**4, X4)
close("T17 equality at (1,1,1,1)", (1**4+3)**4, (1+1+1+1)**4)
# ---- T18: a+b+c=3, a,b,c>=0: sum cbrt(a^2(b+c)) <= 3 cbrt2
Y = norm_sum(nonneg3(), 3)
chk("T18", lambda a,b,c: 3*np.cbrt(2)-(np.cbrt(a*a*(b+c))+np.cbrt(b*b*(c+a))+np.cbrt(c*c*(a+b))), Y)
# ---- T19: (a+x)(b+y)(c+z) >= (cbrt(abc)+cbrt(xyz))^3
X6 = pos(6)
chk("T19", lambda a,b,c,x,y,z: (a+x)*(b+y)*(c+z)-(np.cbrt(a*b*c)+np.cbrt(x*y*z))**3, X6)
# ---- T20: (sum a^3)^2 >= (sum a^2)^3/3
chk("T20", lambda a,b,c: 3*(a**3+b**3+c**3)**2-(a*a+b*b+c*c)**3, P)
# ---- Olympiad problems
# O1 Poland 2001: sum k x_k <= n(n-1)/2 + sum x_k^k
for n in (1, 2, 3, 5, 8):
    Xn = rng.uniform(0, 3, (40000, n)); Xn[:2000] = rng.uniform(0.9, 1.1, (2000, n))
    K = np.arange(1, n+1)
    true(f"O1 n={n}", np.all(n*(n-1)/2 + (Xn**K).sum(1) - (K*Xn).sum(1) >= -1e-9))
    for k in K:
        true(f"O1 termwise k={k} n={n}", np.all(Xn[:, k-1]**k + (k-1) - k*Xn[:, k-1] >= -1e-9)) if n == 8 else None
close("O1 equality x=(7,1,1,1)", 7+2+3+4 - (3*2/2*2 + 7+1+1+1), 0)
# O3 Vietnam 1998: min of three distances = 2 sqrt2 + sqrt6 at x=y=-1/sqrt3
F = lambda x, y: np.hypot(x+1, y-1)+np.hypot(x-1, y+1)+np.hypot(x+2, y+2)
XY = rng.uniform(-6, 6, (400000, 2))
mval = 2*math.sqrt(2)+math.sqrt(6)
true("O3 lower bound", np.all(F(XY[:,0], XY[:,1]) >= mval-1e-9), f"min={F(XY[:,0], XY[:,1]).min():.6f}")
close("O3 equality", float(F(-1/math.sqrt(3), -1/math.sqrt(3))), mval)
pp, qq, xx, yy = sp.symbols('p q x y', real=True)
ident("O3 rotation 1", ((xx+1)**2+(yy-1)**2) - ((xx+yy)**2+(xx-yy+2)**2)/2)
ident("O3 rotation 2", ((xx-1)**2+(yy+1)**2) - ((xx+yy)**2+(xx-yy-2)**2)/2)
ident("O3 rotation 3", ((xx+2)**2+(yy+2)**2) - ((xx+yy+4)**2+(xx-yy)**2)/2)
Pg = rng.uniform(-10, 10, 200000)
true("O3 CS step 2sqrt(p^2+4) >= 2sqrt3 - p", np.all(2*np.sqrt(Pg**2+4) - (2*math.sqrt(3)-Pg) >= -1e-9))
# O4 Czech-Polish-Slovak 2001: prod(a_i^3+1) >= prod(a_i^2 a_{i+1}+1)
for n in (2, 3, 4, 7):
    A = rng.uniform(0.01, 4, (50000, n)); B = np.roll(A, -1, axis=1)
    true(f"O4 n={n}", np.all(np.log(A**3+1).sum(1) - np.log(A**2*B+1).sum(1) >= -1e-10))
    chk(f"O4 Hoelder step n={n}", lambda *c: (lambda Y: (np.log(Y**3+1)*2 + np.log(np.roll(Y,-1,1)**3+1) - 3*np.log(Y**2*np.roll(Y,-1,1)+1)).min(1))(np.column_stack(c)), A)
e5 = np.full(5, 1.7); close("O4 equality at equal a_i", float(np.prod(e5**3+1)), float(np.prod(e5**2*np.roll(e5,-1)+1)))
# O2 JBMO 2002: sum 2/(b(a+b)) >= 27/(a+b+c)^2
chk("O2", lambda a,b,c: (2/(b*(a+b))+2/(c*(b+c))+2/(a*(c+a)))*(a+b+c)**2 - 27, P)
close("O2 equality", (3*2/(1*2))*9, 27)
finish()
