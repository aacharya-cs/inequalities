import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section 2 (Normalisation): tangent line on a+b+c=3, centring / ratio, awkward block, box.
a, b, c, x, y, z, t, s = sp.symbols('a b c x y z t s', positive=True)
P3 = pos3(); P2 = pos(2)
def cyc3(f, a, b, c): return f(a, b, c) + f(b, c, a) + f(c, a, b)
I3 = rng.uniform(0, 3, N)

# T01
chk("T01", lambda a, b, c: 27/(5*(a+b+c)**2) - cyc3(lambda a, b, c: 1/(a*a+(b+c)**2), a, b, c), P3)
f1 = 1/(2*a**2-6*a+9)
ident("T01 slice", 1/(a**2+(3-a)**2) - f1)
close("T01 f(1)", f1.subs(a, 1), 0.2); close("T01 f'(1)", sp.diff(f1, a).subs(a, 1), 2/25)
ident("T01 tangent gap", (2*a+3)/25 - f1 - 2*(a-1)**2*(2*a+1)/(25*(2*a**2-6*a+9)))
close("T01 sum of T", (6+9)/25, 0.6)
# T02
chk("T02", lambda a, b, c: cyc3(lambda a, b, c: (b+c)/(4*a+b+c), a, b, c) - 1, P3)
ident("T02 gap", (3-a)/(3+3*a) - (2-a)/3 - (a-1)**2/(3*(1+a)))
# T03 (sum 4a^2/(4a^2+3(b+c)^2) >= 3/4)
chk("T03", lambda a, b, c: cyc3(lambda a, b, c: 4*a*a/(4*a*a+3*(b+c)**2), a, b, c) - 0.75, P3)
f3 = 4*a**2/(7*a**2-18*a+27)
ident("T03 normalised term", 4*a**2/(4*a**2+3*(3-a)**2) - f3)
ident("T03 gap", f3 - (9*a-5)/16 - 9*(a-1)**2*(15-7*a)/(16*(7*a**2-18*a+27)))
close("T03 f'(1)", sp.diff(f3, a).subs(a, 1), 9/16)
true("T03 tangent fails near 3", float((f3 - (9*a-5)/16).subs(a, 2.9)) < 0, "f(2.9) < T(2.9)")
close("T03 bound at 15/7", float(f3.subs(a, sp.Rational(15, 7))), 25/28)
chk("T03 f increasing on (15/7,3)", lambda u: sp.lambdify(a, sp.diff(f3, a))(u), rng.uniform(15/7, 3, (N, 1)))
true("T03 denominator positive", 18**2 - 4*7*27 < 0)
# T04
chk("T04", lambda a, b, c: cyc3(lambda a, b, c: a*a/(b+c), a, b, c) - 1.5*(a*a+b*b+c*c)/(a+b+c), P3)
g4 = a**2/(3-a) - a**2/2
ident("T04 gap", g4 - (a-1)/4 - (a-1)**2*(2*a+3)/(4*(3-a)))
close("T04 g'(1)", sp.diff(g4, a).subs(a, 1), 0.25)
# T05
chk("T05", lambda a, b: a+b - np.sqrt((a*a+b*b)/2) - np.sqrt(a*b), P2)
T1 = rng.uniform(-1, 1, (N, 1))
chk("T05 centred", lambda t: 2 - np.sqrt(1+t*t) - np.sqrt(1-t*t), T1)
chk("T05 var QM+HM", lambda a, b: a+b - np.sqrt((a*a+b*b)/2) - 2*a*b/(a+b), P2)
ident("centre AM GM QM HM", sum(e**2 for e in sp.Matrix([((1+t)+(1-t))/2, (1+t)*(1-t), ((1+t)**2+(1-t)**2)/2, 2*(1+t)*(1-t)/2])
      - sp.Matrix([1, 1-t**2, 1+t**2, 1-t**2])))
# T06
chk("T06", lambda a, b: 1 - 8*a*b*(a*a+b*b)/(a+b)**4, P2)
ident("T06 centred", ((1+t)+(1-t))**4 - 8*(1+t)*(1-t)*((1+t)**2+(1-t)**2) - 16*t**4)
# T07
chk("T07", lambda a, b: 4*(a+b)**3 - 27*a*a*b, P2)
ident("T07 factor", 4*(t+1)**3 - 27*t**2 - (t-2)**2*(4*t+1))
# T08
chk("T08", lambda a, b: (a+b)/2*np.sqrt(a*b) - np.sqrt((a*a+b*b)/2)*2*a*b/(a+b), P2)
# T09
chk("T09", lambda a, b, c: a/b+b/c+c/a - (a*b+b*c+c*a)/np.cbrt((a*b*c)**2), P3)
chk("T09 weighted AM-GM", lambda a, b, c: (a*a*c + 2*b*b*a)/3 - np.cbrt(a**4*b**4*c), P3)
al, be, ga = sp.Rational(1, 3), sp.Rational(2, 3), 0
ident("T09 weights", (2*al+be-sp.Rational(4, 3))**2 + (2*be+ga-sp.Rational(4, 3))**2 + (2*ga+al-sp.Rational(1, 3))**2 + (al+be+ga-1)**2)
ident("T09 a/b = a^2 c on abc=1", (a/b).subs(c, 1/(a*b)) - (a**2*c).subs(c, 1/(a*b)))
chk("T09 var companion", lambda a, b, c: a/b+b/c+c/a - (a+b+c)/np.cbrt(a*b*c), P3)
chk("T09 var companion AM-GM", lambda a, b, c: (2*a*a*c + b*b*a)/3 - np.cbrt(a**5*b**2*c**2), P3)
# T10
chk("T10", lambda a, b, c: (a/b+b/c+c/a)**2 - (a+b+c)*(1/a+1/b+1/c), P3)
ident("T10 rhs", (a+b+c)*(1/a+1/b+1/c) - (3 + (a/b+b/c+c/a) + (b/a+c/b+a/c)))
ident("T10 1/x = yz", (b/a) - (b/c)*(c/a))
ident("T10 final", 2*s**2-3*s-9 - (2*s+3)*(s-3))
# T11
chk("T11", lambda a, b, c: a*a/b+b*b/c+c*c/a - np.sqrt(3*(a*a+b*b+c*c)), P3)
chk("T11 Holder", lambda a, b, c: (a*a/b+b*b/c+c*c/a)**2*(a*a*b*b+b*b*c*c+c*c*a*a) - (a*a+b*b+c*c)**3, P3)
# T12 (normalised M=1)
B = rng.uniform(0, 1, (N, 3)); B[:N//10, 1] = 1.0; B[N//10:N//5, 2] = 0.0
F12 = lambda a, b, c: 1 + a*a*b + b*b*c + c*c*a - a*a - b*b - c*c
chk("T12", F12, B)
Mv = np.exp(rng.uniform(-3, 3, (N, 1)))
chk("T12 homogeneous", lambda a, b, c, M: a*a*b+b*b*c+c*c*a+M**3 - M*(a*a+b*b+c*c), np.hstack([B*Mv, Mv]))
F12s = 1 + a**2*b + b**2*c + c**2*a - a**2 - b**2 - c**2
ident("T12 b=1", F12s.subs(b, 1) - c*(1 - c + a*c))
ident("T12 a=1", F12s.subs(a, 1) - b*(1 - b + b*c))
ident("T12 a=0,c=1", F12s.subs({a: 0, c: 1}) - 0)
ident("T12 edges", F12s.subs({b: 1, c: 0})**2 + F12s.subs({a: 1, b: 0})**2 + F12s.subs({a: 0, c: 1})**2)
true("T12 vertices", all(abs(F12(*v) - (1 if sum(v) in (0, 3) else 0)) < 1e-12 for v in np.array(np.meshgrid([0,1],[0,1],[0,1])).T.reshape(-1, 3)), "1,0,0,1")
# T13
chk("T13", lambda a, b, c: 1 - (a+b+c - a*b - b*c - c*a), B)
ident("T13 identity", (a+b+c-(a*b+b*c+c*a)) - (1 - a*b*c - (1-a)*(1-b)*(1-c)))
# T14
B2 = rng.uniform(0, 1, (N, 3)); B2[:N//10] = np.round(B2[:N//10]); B2[N//10:N//5, 1:] = 0
F14 = lambda a, b, c: 1 - (a/(b+c+1) + b/(c+a+1) + c/(a+b+1) + (1-a)*(1-b)*(1-c))
chk("T14", F14, B2)
true("T14 equality cases", all(abs(F14(*v)) < 1e-12 for v in [(0.3, 0, 0), (1, 1, 0), (1, 0, 1), (1, 1, 1), (0, 0, 0), (0, 0.7, 0)]), "{0,1}^3 and two zeros")
chk("T14 AM-GM step", lambda b, c: 1 - (1-b)*(1-c)*(1+b+c), rng.uniform(0, 1, (N, 2)))
# T15
chk("T15", lambda a, b, c: a**3+b**3+c**3+6-3*(a+b+c), P3)
ident("T15 termwise", a**3 - 3*a + 2 - (a-1)**2*(a+2))
true("T15 sibling fails", 3*0.125 < 1.5, "a=b=c=1/2")
chk("T15 sibling true on slice", lambda a, b, c: a**3+b**3+c**3-(a+b+c), norm_sum(P3, 3))
# T16
chk("T16", lambda a, b, c: (a+b)**2+(a+b+4*c)**2 - 100*a*b*c/(a+b+c), P3)
ident("T16 reduced", (4+(2+4*c)**2)*(2+c) - 100*c - 4*(2*c-1)**2*(c+4))
close("T16 equality", (2**2 + (2+2)**2) - 100*0.5/2.5, 0)
# T17
R2 = reals(2)
chk("T17", lambda a, b: (a*a+b*b)**3 - (a**3+b**3)**2, R2)
ident("T17 ratio", (t**2+1)**3 - (t**3+1)**2 - t**2*(3*t**2-2*t+3))
# T18
N3n = nonneg3()
chk("T18", lambda a, b, c: a/np.sqrt(b*b+c*c)+b/np.sqrt(c*c+a*a)+c/np.sqrt(a*a+b*b) - 2, N3n)
chk("T18 term bound", lambda u: u/np.sqrt(1-u*u) - 2*u*u, rng.uniform(0, 1, (N, 1)))
close("T18 equality (1,1,0)", 1/1 + 1/1 + 0, 2)
close("T18 centre", 3/math.sqrt(2), 2.1213203435596424)
# ---- Olympiad problems (o2..o7) ----
u_ = sp.symbols('u', nonnegative=True); tr = sp.symbols('tr', real=True)
# o2 Ireland 2023 P8
S3 = norm_sum(P3, 3)
chk("o2", lambda a, b, c: (a+b)/(c+2)+(b+c)/(a+2)+(c+a)/(b+2)-2, S3)
ident("o2 tangent", (3-c)/(c+2) - (sp.Rational(2,3)-sp.Rational(5,9)*(c-1)) - 5*(c-1)**2/(9*(c+2)))
# o3 JBMO 2004 P1
R2 = rng.uniform(-10, 10, (N, 2))
chk("o3", lambda x, y: 2*math.sqrt(2)/np.sqrt(x*x+y*y)-(x+y)/(x*x-x*y+y*y), R2)
ident("o3 slice x^2+y^2=2", (6-s**2)/2 - (2 - (s**2-2)/2))
ident("o3 factor", 6-s**2-s - (-(s+3)*(s-2)))
close("o3 equality x=y=1", 2/1, 2*math.sqrt(2)/math.sqrt(2))
# o4 Ireland 2001 P5
chk("o4a", lambda a, b: (a*a+10*a*b+b*b)/12-np.cbrt(a*a*b*b*(a+b)**2/4), P2)
chk("o4b", lambda a, b: (a*a+a*b+b*b)/3-np.cbrt(a*a*b*b*(a+b)**2/4), rng.uniform(-10, 10, (N, 2)))
ident("o4 centred", ((1+tr)**2*(1-tr)**2*4/4) - (1-tr**2)**2)
ident("o4 rhs centred", ((1+tr)**2+10*(1+tr)*(1-tr)+(1-tr)**2)/12 - (1+2*(1-tr**2))/3)
ident("o4 discriminant identity", 4*(tr**2+tr+1)**3-27*tr**2*(tr+1)**2 - (tr-1)**2*(tr+2)**2*(2*tr+1)**2)
for (A, B) in [(1, 1), (1, -2), (-2, 1), (2, -1), (1, -0.5)]:
    close(f"o4 equality {(A, B)}", (A*A+A*B+B*B)/3, np.cbrt(A*A*B*B*(A+B)**2/4))
ident("o4 part2 from part1", (a*a+a*b+b*b)/3-(a*a+10*a*b+b*b)/12 - (a-b)**2/4)
# o5 Ireland 2012 P5
chk("o5", lambda x, y: (x+y)**5-12*x*y*(x**3+y**3), P2)
ident("o5 centred", (2**5 - 12*(1+tr)*(1-tr)*((1+tr)**3+(1-tr)**3)) - 8*(3*tr**2-1)**2)
rt = 2+math.sqrt(3); close("o5 equality x/y=2+sqrt3", (rt+1)**5, 12*rt*(rt**3+1))
true("o5 K=12.01 fails at x/y=2+sqrt3", (rt+1)**5 < 12.01*rt*(rt**3+1))
# o6 Ireland 2005 P5
N3 = nonneg3()
D2 = lambda a, b, c: (a-b)**2+(b-c)**2+(c-a)**2
M6 = lambda a, b, c: a*a+b*b+c*c-3*np.cbrt(a*a*b*b*c*c)
chk("o6 left", lambda a, b, c: M6(a, b, c)-D2(a, b, c)/3, N3)
chk("o6 right", lambda a, b, c: D2(a, b, c)-M6(a, b, c), N3)
ident("o6 left reduces", (a*a+b*b+c*c) - ((a-b)**2+(b-c)**2+(c-a)**2)/3 - (a+b+c)**2/3)
close("o6 right equality (1,1,0)", D2(1, 1, 0), M6(1, 1, 0))
# o7 Ireland 2024 P8
B7 = rng.uniform(0, 1, (N, 2)) + 1e-9
chk("o7 (c=1)", lambda a, b: (a+10*b)*(b+22)*(1+7*a)-2024*a*b, B7)
close("o7 11*23*8", 11*23*8, 2024)
close("o7 exponents", 1/11+7/8, 85/88); close("o7 exponents b", 10/11+1/23, 241/253)
true("o7 decoy (3,4,2)", (3+40)*(4+44)*(2+21) < 2024*3*4*2, str((3+40)*(4+44)*(2+21)))
finish()
