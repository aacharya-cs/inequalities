import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section 2 (Homogenisation): pad, term-wise, abc=1 substitutions, root bridges, one-sided constraints.
a, b, c, x, y, z, t = sp.symbols('a b c x y z t', positive=True)
P3 = pos3(); N3 = nonneg3()
S1 = norm_sum(P3, 1); S1n = norm_sum(N3, 1); S3 = norm_sum(P3, 3); S3n = norm_sum(N3, 3); S2 = norm_sum(P3, 2)
Pr1 = norm_prod(P3, 1.0)
def cyc3(f, a, b, c): return f(a, b, c) + f(b, c, a) + f(c, a, b)
def symsum(f): return sum(f(*pp) for pp in [(a,b,c),(a,c,b),(b,a,c),(b,c,a),(c,a,b),(c,b,a)])
p_, q_, r_ = a+b+c, a*b+b*c+c*a, a*b*c
schur = a*(a-b)*(a-c) + b*(b-c)*(b-a) + c*(c-a)*(c-b)
sym_a2b = symsum(lambda u, v, w: u**2*v)

# T01: p=1, sum a^4 + abc >= sum a^3(b+c) ; padded difference = Schur t=2
chk("T01", lambda a, b, c: a**4+b**4+c**4+a*b*c-(a**3*(b+c)+b**3*(c+a)+c**3*(a+b)), S1n)
schur2 = a**2*(a-b)*(a-c) + b**2*(b-c)*(b-a) + c**2*(c-a)*(c-b)
ident("T01 padded = Schur t=2", a**4+b**4+c**4 + r_*p_ - (a**3*(b+c)+b**3*(c+a)+c**3*(a+b)) - schur2)
close("T01 centre", 3/81 + 1/27, 6/81); close("T01 (1/2,1/2,0)", 2/16, 2/16)
close("T01 k>=1 forced at centre", (6/81 - 3/81)*27, 1)
chk("T01 slice p=3", lambda a, b, c: a**4+b**4+c**4+3*a*b*c-(a**3*(b+c)+b**3*(c+a)+c**3*(a+b)), S3n)
# T05 variation: sum (b+c)/(2a+b+c) >= 3/2
chk("T05 var", lambda a, b, c: cyc3(lambda a, b, c: (b+c)/(2*a+b+c), a, b, c) - 1.5, P3)
ident("T05 var denominators", sum(((b+c)*(2*a+b+c)).subs({a:u, b:v, c:w}, simultaneous=True) for u, v, w in [(a,b,c),(b,c,a),(c,a,b)])
      - (2*(a**2+b**2+c**2) + 6*q_))
ident("T05 var final", 4*p_**2 - sp.Rational(3, 2)*(2*(a**2+b**2+c**2)+6*q_) - ((a**2+b**2+c**2) - q_))
# T02
chk("T02", lambda a, b, c: a**3+b**3+c**3-(a*a+b*b+c*c), S3)
ident("T02 padded", 3*(a**3+b**3+c**3) - p_*(a**2+b**2+c**2) - (2*(a**3+b**3+c**3) - sym_a2b))
# T03
chk("T03", lambda a, b, c: a**3+b**3+c**3+3-2*(a*a+b*b+c*c), S3n)
ident("T03 padded", 9*(a**3+b**3+c**3) + p_**3 - 6*p_*(a**2+b**2+c**2) - (3*schur + (a**3+b**3+c**3-3*r_)))
close("T03 (3/2,3/2,0) not equality", 2*1.5**3 + 3 - 2*2*1.5**2, 0.75)
# T04
chk("T04", lambda a, b, c: cyc3(lambda a, b, c: (a*a+b)/(b+c), a, b, c) - 2, S1)
ident("T04 term split", (a**2 + b*p_)/(b+c) - (a*(a+b)/(b+c) + b))
ua, ub, uc = a/(b+c), b/(c+a), c/(a+b)
D = (a-c)*ua + (b-a)*ub + (c-b)*uc
ident("T04 D form 1", D - ((a-c)*(ua-ub) + (c-b)*(uc-ub)))
ident("T04 D form 2", D - ((b-a)*(ub-uc) + (a-c)*(ua-uc)))
ident("T04 D = sum a(a-c)/(b+c)", D - cyc3(lambda a, b, c: a*(a-c)/(b+c), a, b, c))
ident("T04 sum a(a+b)/(b+c) - p = D", cyc3(lambda a, b, c: a*(a+b)/(b+c), a, b, c) - p_ - D)
chk("T04 D>=0", lambda a, b, c: (a-c)*a/(b+c) + (b-a)*b/(c+a) + (c-b)*c/(a+b), P3)
# T05
chk("T05", lambda a, b, c: cyc3(lambda a, b, c: (1+a)/(1-a), a, b, c) - 6, S1)
ident("T05 term", (2*a+b+c)/(b+c) - (1 + 2*a/(b+c)))
# T06
chk("T06", lambda a, b, c: 0.75 - cyc3(lambda a, b, c: a/(1+a), a, b, c), S1)
chk("T06 HM step", lambda a, b, c: 0.25*(a/(a+b)+a/(a+c)) - a/(2*a+b+c), P3)
# T07
chk("T07", lambda a, b, c: cyc3(lambda a, b, c: a*b/(c+a*b), a, b, c) - 0.75, S1)
ident("T07 factor", c*p_ + a*b - (c+a)*(c+b))
ident("T07 pqr", cyc3(lambda a, b, c: a*b/((c+a)*(c+b)), a, b, c) - (p_*q_-3*r_)/(p_*q_-r_))
ident("T07 final", 4*(p_*q_-3*r_) - 3*(p_*q_-r_) - (p_*q_ - 9*r_))
chk("pq>=9r", lambda a, b, c: (a+b+c)*(a*b+b*c+c*a) - 9*a*b*c, P3)
# T08
Q3 = P3 * np.sqrt(3/(P3[:,0]*P3[:,1]+P3[:,1]*P3[:,2]+P3[:,2]*P3[:,0]))[:, None]
chk("T08", lambda a, b, c: 0.75 - (1/(a*a+3)+1/(b*b+3)+1/(c*c+3)), Q3)
ident("T08 factor", a**2 + q_ - (a+b)*(a+c))
ident("T08 sum", cyc3(lambda a, b, c: 1/((a+b)*(a+c)), a, b, c) - 2*p_/((a+b)*(b+c)*(c+a)))
ident("T08 homog", 9*(p_*q_ - r_) - 8*p_*q_ - (p_*q_ - 9*r_))
ident("(a+b)(b+c)(c+a)=pq-r", (a+b)*(b+c)*(c+a) - (p_*q_ - r_))
# T09
chk("T09", lambda a, b, c: 1/(1+2*a)+1/(1+2*b)+1/(1+2*c) - 1, Pr1)
A9 = y*z/x**2
ident("T09 term", 1/(1+2*A9) - x**2/(x**2+2*y*z))
ident("T09 product", (y*z/x**2)*(z*x/y**2)*(x*y/z**2) - 1)
chk("T09 denominator bound", lambda x, y, z: x*x/(x*x+2*y*z) - x*x/(x*x+y*y+z*z), P3)
ident("T09 cube route term", (x*y*z/(x*y*z+2*x**3)) - y*z/(y*z+2*x**2))
ident("T09 Engel exact", (x*y+y*z+z*x)**2 - ((y*z)**2+(z*x)**2+(x*y)**2 + 2*x*y*z*(x+y+z)))
for kk in [0.5, 1.0, 1.5]:
    tt = 1e4
    true(f"T09 var k={kk} fails", 2/(1+kk*tt) + 1/(1+kk/tt**2) < 3/(1+kk), "(t,t,1/t^2)")
chk("T09 var c2calculus-09", lambda a, b, c: cyc3(lambda a, b, c: 1/(a*a+a+1), a, b, c) - 1, Pr1)
ident("T09 var term", 1/(A9**2+A9+1) - x**4/(x**4+x**2*y*z+y**2*z**2))
chk("T09 var Engel final", lambda x, y, z: (x*y)**2+(y*z)**2+(z*x)**2 - x*y*z*(x+y+z), P3)
# T10 (abc=1: ab+bc+ca >= sum sqrt)
chk("T10", lambda a, b, c: a*b+b*c+c*a-(np.sqrt(a)+np.sqrt(b)+np.sqrt(c)), Pr1)
chk("T10 Muirhead", lambda x, y, z: x**6*y**6+y**6*z**6+z**6*x**6 - x**3*y**3*z**3*(x**3+y**3+z**3), P3)
ident("T10 padded right side", x**3*y**3*z**3*(x**3+y**3+z**3) - (x**6*y**3*z**3+y**6*z**3*x**3+z**6*x**3*y**3))
close("T10 equality", 3.0, 3.0)
# T11
chk("T11", lambda x, y, z: 1 - (y/(x+2*y)+z/(y+2*z)+x/(z+2*x)), P3)
ident("T11 ratio", y/(x+2*y) - 1/(x/y + 2))
ident("T11 clear", (a+2)*(b+2)*(c+2) - ((b+2)*(c+2)+(c+2)*(a+2)+(a+2)*(b+2)) - (r_ + q_ - 4))
chk("T11 abc=1 form", lambda a, b, c: 1 - (1/(a+2)+1/(b+2)+1/(c+2)), Pr1)
# T12
chk("T12", lambda a, b, c: cyc3(lambda a, b, c: 1/(a**5*(b+2*c)**2), a, b, c) - 1/3, Pr1)
ident("T12 substitution", (1/((1/x)**5*(1/y+2/z)**2)) - x**5*y**2*z**2/(2*y+z)**2)
chk("T12 Holder", lambda x, y, z: cyc3(lambda x, y, z: x**3/(2*y+z)**2, x, y, z)*(3*(x+y+z))**2 - (x+y+z)**3, P3)
# T13
Q = norm_sq(P3, 3)
chk("T13", lambda a, b, c: a+b+c-(a*b+b*c+c*a), Q)
chk("T13 homog", lambda a, b, c: (a+b+c)*np.sqrt((a*a+b*b+c*c)/3) - (a*b+b*c+c*a), P3)
chk("T13 var p>=3abc", lambda a, b, c: a+b+c-3*a*b*c, Q)
# T14
chk("T14", lambda a, b, c: 1/(a+b)+1/(b+c)+1/(c+a) - 1.5, Q)
# T15
Qq = P3 * np.sqrt(3/(P3[:,0]*P3[:,1]+P3[:,1]*P3[:,2]+P3[:,2]*P3[:,0]))[:, None]
Nq = N3[(N3[:,0]*N3[:,1]+N3[:,1]*N3[:,2]+N3[:,2]*N3[:,0]) > 0]
Nq = Nq * np.sqrt(3/(Nq[:,0]*Nq[:,1]+Nq[:,1]*Nq[:,2]+Nq[:,2]*Nq[:,0]))[:, None]
chk("T15", lambda a, b, c: a**3+b**3+c**3+6*a*b*c-9, Qq)
chk("T15 nonneg", lambda a, b, c: a**3+b**3+c**3+6*a*b*c-9, Nq)
ident("T15 Schur step", (a**3+b**3+c**3+6*r_ - p_*q_) - (p_**3 - 4*p_*q_ + 9*r_))
ident("Schur pqr", p_**3 - 4*p_*q_ + 9*r_ - schur)
close("T15 (t,t,0) p", 2*math.sqrt(3), 2*math.sqrt(3))
# T16
X16 = P3 * (rng.uniform(0, 3, N) / P3.sum(1))[:, None]
F16 = lambda a, b, c: 1/(1+a)+1/(1+b)+1/(1+c) - 1.5
chk("T16", F16, X16); chk("T16 boundary", F16, norm_sum(P3, 3))
chk("T16 CS", lambda a, b, c: 1/(1+a)+1/(1+b)+1/(1+c) - 9/(3+a+b+c), P3)
chk("T16 tempting pad is an upper bound", lambda a, b, c: 1/(a+(a+b+c)/3) - 1/(1+a), X16)
for k in [1.0, 2.0, 5.0]:
    chk(f"T16 var p<=k={k}", lambda a, b, c, k=k: 1/(1+a)+1/(1+b)+1/(1+c)-9/(3+k), P3 * (rng.uniform(0, k, N)/P3.sum(1))[:, None])
true("T16 reversed fails", 3/3 < 1.5, "a=b=c=2 gives 1")
chk("T16 var a+1/a >= 6", lambda a, b, c: a+b+c+1/a+1/b+1/c-6, P3)
# T17
lam = np.exp(rng.uniform(0, 3, N))[:, None]
X17 = Pr1 * lam**(1/3)
chk("T17", lambda a, b, c: a**3+b**3+c**3-(a+b+c), X17)
chk("T17 Muirhead", lambda x, y, z: x**9+y**9+z**9 - (x*y*z)**2*(x**3+y**3+z**3), P3)
true("T17 fails abc<=1", 3*0.125 < 1.5, "a=b=c=1/2")
# T18
M = P3[P3.sum(1) >= P3.prod(1)]
chk("T18", lambda a, b, c: a*a+b*b+c*c - math.sqrt(3)*a*b*c, M)
close("T18 equality", 9, math.sqrt(3)*3*math.sqrt(3))
chk("q^2>=3pr", lambda a, b, c: (a*b+b*c+c*a)**2 - 3*a*b*c*(a+b+c), P3)
# T19 decoy
X19 = Pr1 * lam**(1/3)
chk("T19", lambda a, b, c: 1 - cyc3(lambda a, b, c: 1/(a+b+1), a, b, c), X19)
true("T19 tempting step false", 1/5 > 1/6, "a=b=c=2")
chk("T19 Example abc1", lambda a, b, c: 1 - cyc3(lambda a, b, c: 1/(a+b+1), a, b, c), Pr1)
# T20 (a+b+c=3: 3 sum cbrt + 3 >= 4q)
chk("T20", lambda a, b, c: 3*(np.cbrt(a)+np.cbrt(b)+np.cbrt(c)) + 3 - 4*(a*b+b*c+c*a), S3n)
chk("T20 termwise", lambda a: 2*a*a + 3*np.cbrt(a) - 5*a, np.abs(reals(1, s=20)))
ident("T20 constraint", (p_**2 - (a**2+b**2+c**2)) - 2*q_)
close("T20 weights", 2*2 + 3*sp.Rational(1,3), 5)
close("T20 equality", 3*3 + 3, 4*3)
# T21
chk("T21", lambda a, b, c: cyc3(lambda a, b, c: a/(1-a)**2, a, b, c) - 2.25, S1)
chk("T21 CS", lambda a, b, c: cyc3(lambda a, b, c: a/(b+c)**2, a, b, c)*(a+b+c) - cyc3(lambda a, b, c: a/(b+c), a, b, c)**2, P3)
# T22
chk("T22", lambda a, b, c: 1/(2-a)+1/(2-b)+1/(2-c) - 2.25, S2)
# ---- Olympiad problems (o1..o12) ----
X2 = pos(2); u_, v_ = sp.symbols('u v', positive=True)
# o1 Ireland 2015 P6: x,y>=0, x+y<=1
Q = rng.uniform(0, 1, (N, 2)); Q = Q[Q.sum(1) <= 1]
chk("o1", lambda x, y: 5*x*(1-x)+5*y*(1-y)-8*x*y, Q)
chk("o1 padded: rhs >= 10xy", lambda x, y: 5*x*(1-x)+5*y*(1-y)-10*x*y, Q)
for pt in [(0,0),(1,0),(0,1)]: close(f"o1 equality {pt}", 5*pt[0]*(1-pt[0])+5*pt[1]*(1-pt[1])-8*pt[0]*pt[1], 0)
true("o1 no other equality (x+y=1, xy>0)", 5*0.3*0.7+5*0.7*0.3-8*0.21 > 0)
# o2 Ireland 2010 P3
chk("o2a", lambda a, b, c: a*b+b*c+c*a-9*a*b*c, S1)
chk("o2b", lambda a, b, c: 0.25+3*a*b*c-(a*b+b*c+c*a), S1n)
ident("o2b padded minus Schur", p_**3+12*r_-4*p_*q_ - (schur + 3*r_))
close("o2b approached at (1/2,1/2,0)", 0.25+0-(0.25), 0)
# o3 Czech-Slovak 2005
chk("o3", lambda a, b, c: a/((a+1)*(b+1))+b/((b+1)*(c+1))+c/((c+1)*(a+1))-0.75, Pr1)
ident("o3 cleared", 4*(a*(c+1)+b*(a+1)+c*(b+1)) - 3*(a+1)*(b+1)*(c+1) - (p_+q_-3*r_-3))
close("o3 equality", 3*(1/4), 0.75)
# o4 Ireland 2008 P2
d_ = sp.symbols('d', positive=True)
P4 = pos(4); P4 = P4/np.sqrt((P4**2).sum(1, keepdims=True))
chk("o4", lambda a, b, c, d: 3/32-a*b*c*d*(a*b+a*c+a*d+b*c+b*d+c*d), P4)
ident("o4 factor", (lambda d: a**2*b**2*c*d+a*b**2*c**2*d+a*b*c**2*d**2+a**2*b*c*d**2+a**2*b*c**2*d+a*b**2*c*d**2 - a*b*c*d*(a*b+a*c+a*d+b*c+b*d+c*d))(d_))
ident("o4 3S-2e2", 3*(a*a+b*b+c*c+d_*d_)-2*(a*b+a*c+a*d_+b*c+b*d_+c*d_) - ((a-b)**2+(a-c)**2+(a-d_)**2+(b-c)**2+(b-d_)**2+(c-d_)**2))
close("o4 equality 1/2", (1/16)*(6/4), 3/32)
# o5 Japan 2005 P3
chk("o5", lambda a, b, c: 1-(a*np.cbrt(1+b-c)+b*np.cbrt(1+c-a)+c*np.cbrt(1+a-b)), S1)
ident("o5 AM-GM sum", sum(w*(w2+2*w3+2) for w, w2, w3 in [(a,a,b),(b,b,c),(c,c,a)]) - (p_**2+2*p_))
# o6 Baltic Way 2005 P5
chk("o6", lambda a, b, c: 1-(a/(a*a+2)+b/(b*b+2)+c/(c*c+2)), Pr1)
chk("o6 a^2+2>=2a+1 step", lambda a, b, c: 1-(a/(2*a+1)+b/(2*b+1)+c/(2*c+1)), Pr1)
ident("o6 split", a/(2*a+1) - (sp.Rational(1,2) - 1/(2*(2*a+1))))
# o7 Baltic Way 2004 P3
for n in [1, 2, 3, 5]:
    chk(f"o7 n={n}", lambda a, b, c, n=n: 1-(1/(a**n+b**n+1)+1/(b**n+c**n+1)+1/(c**n+a**n+1)), Pr1)
chk("o7 x^3+y^3>=xy(x+y)", lambda x, y: x**3+y**3-x*y*(x+y), X2)
# o8 Baltic Way 2003 P3
chk("o8", lambda x, y, z: (1+x)*(1+y)*(1+z)-2*(1+np.cbrt(y/x)+np.cbrt(z/y)+np.cbrt(x/z)), Pr1)
chk("o8 2cbrt(y/x) <= ((2y+z)+(2/x+1/z))/3", lambda x, y, z: (2*y+z+2/x+1/z)/3-2*np.cbrt(y/x), Pr1)
ident("o8 y/x = y^2 z on xyz=1", (y/x - y**2*z).subs(z, 1/(x*y)))
ident("o8 y/x = 1/(x^2 z) on xyz=1", (y/x - 1/(x**2*z)).subs(z, 1/(x*y)))
ident("o8 expansion", ((1+x)*(1+y)*(1+z) - (2+x+y+z+1/x+1/y+1/z)).subs(z, 1/(x*y)))
# o9 Ireland 2006 P8
Y = rng.uniform(1e-6, 1, N); Xv = 1-2*Y*0.5*2; Y = Y[(1-2*Y) > 0]; Xv = 1-2*Y
chk("o9", lambda x, y: 1/x+2/y-25/(1+48*x*y*y), np.column_stack([Xv, Y]))
L9 = (2*t+1)*(t+2)/t; R9 = 25*(t+2)**3/((t+2)**3+48*t)
ident("o9 homogenised lhs", ((x+2*y)/x+2*(x+2*y)/y).subs(x, t*y) - L9)
ident("o9 homogenised rhs", (25*(x+2*y)**3/((x+2*y)**3+48*x*y**2)).subs(x, t*y) - R9)
ident("o9 difference", L9 - R9 - 2*(t+2)*(t-1)**2*(t-2)**2/(t*((t+2)**3+48*t)))
close("o9 equality x=y=1/3", 1/(1/3)+2/(1/3) - 25/(1+48/27), 0)
close("o9 equality x=1/2,y=1/4", 2+8 - 25/(1+48*0.5/16), 0)
# o10 Ireland 2008 P10
G1 = np.vstack([Pr1, Pr1*np.exp(rng.uniform(0, 3, (N, 1)))])
F10 = lambda x, y, z: (1+x+y)**2+(1+y+z)**2+(1+z+x)**2
chk("o10a", lambda x, y, z: F10(x, y, z)-27, G1)
chk("o10b", lambda x, y, z: 3*(x+y+z)**2-F10(x, y, z), G1)
ident("o10 expansion", (1+a+b)**2+(1+b+c)**2+(1+c+a)**2 - (3+4*p_+p_**2+(a*a+b*b+c*c)))
ident("o10b reduces", 3*p_**2-((1+a+b)**2+(1+b+c)**2+(1+c+a)**2) - ((p_-2)**2+2*q_-7))
# o11 ISL 2004 A5
Qc = P3/np.sqrt((P3[:,0]*P3[:,1]+P3[:,1]*P3[:,2]+P3[:,2]*P3[:,0]))[:, None]
chk("o11", lambda a, b, c: 1/(a*b*c)-(np.cbrt(1/a+6*b)+np.cbrt(1/b+6*c)+np.cbrt(1/c+6*a)), Qc)
s3 = 1/math.sqrt(3); close("o11 equality", 3*np.cbrt(math.sqrt(3)+6*s3), 1/s3**3)
chk("o11 q^2>=3pr", sp.lambdify((a, b, c), q_**2-3*p_*r_), P3)
chk("o11 q^3>=27r^2", sp.lambdify((a, b, c), q_**3-27*r_**2), P3)
# o12 USAMO 2011 P1
Cn = P3*np.sqrt(4/(2*(P3**2).sum(1)+2*(P3[:,0]*P3[:,1]+P3[:,1]*P3[:,2]+P3[:,2]*P3[:,0])))[:, None]
Cn = np.vstack([Cn, Cn*rng.uniform(0.05, 1, (N, 1))])
chk("o12", lambda a, b, c: (a*b+1)/(a+b)**2+(b*c+1)/(b+c)**2+(c*a+1)/(c+a)**2-3, Cn)
ident("o12 padded numerator", 2*a*b + (a*a+b*b+c*c) + q_ - ((a+b)**2+(c+a)*(c+b)))
sa = 1/math.sqrt(3); close("o12 equality", 3*(sa*sa+1)/(4*sa*sa), 3)
finish()
