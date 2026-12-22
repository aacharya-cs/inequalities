import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section c2-symmetric (T2.x keys c2symmetric-NN)
a, b, c, d, t, s, q, x = sp.symbols('a b c d t s q x', real=True)
R = sp.Rational
X = pos3(); X0 = nonneg3()
def nes(a, b, c): return a/(b+c) + b/(c+a) + c/(a+b)
P_ = lambda a, b, c: (a+b)*(b+c)*(c+a)
q_ = lambda a, b, c: a*b+b*c+c*a
S2 = lambda a, b, c: a*a+b*b+c*c

# 01 test bed
chk("01 Nesbitt+4abc/P>=2", lambda a,b,c: nes(a,b,c)+4*a*b*c/P_(a,b,c)-2, X0)
ident("01 SOS form", nes(a,b,c)+4*a*b*c/P_(a,b,c)-2 - ((a-b)**2*(a+b-c)+(b-c)**2*(b+c-a)+(c-a)**2*(c+a-b))/(2*P_(a,b,c)))
close("01 equality (1,1,0)", nes(1,1,1e-12)+0-2, 0); close("01 equality (1,1,1)", nes(1,1,1)+0.5-2, 0)
true("01 k>4 fails at (1,1,0)", nes(1,1,0) + 0 < 1.5 + 4.1/8)
true("01 variation 1/a+1/b+1/c<S2 at (.6,.6,1.8)", 1/.6+1/.6+1/1.8 < .36+.36+3.24)
# 02
chk("02", lambda a,b,c: nes(a,b,c)-1.5-(S2(a,b,c)-q_(a,b,c))/(a+b+c)**2, X)
ident("02 p^2-(a+c)(b+c)", (a+b+c)**2-(a+c)*(b+c) - ((a+b+c)*(a+b)-a*b))
# 03
chk("03", lambda a,b,c: S2(a,b,c)/q_(a,b,c)+0.5-nes(a,b,c), X)
ident("03 SOS", S2(a,b,c)/q_(a,b,c)+R(1,2)-nes(a,b,c) - sum(z**2*(u-v)**2/(2*q_(a,b,c)*(u+z)*(v+z)) for u,v,z in [(a,b,c),(b,c,a),(c,a,b)]))
# 04
f4 = lambda a,b,c: (a+b+c)*(1/a+1/b+1/c)-5-4*S2(a,b,c)/q_(a,b,c)
chk("04", f4, X)
ident("04 SOS", f4(a,b,c) - sum((u-v)**2*(q_(a,b,c)-2*u*v)/(u*v*q_(a,b,c)) for u,v in [(a,b),(b,c),(c,a)]))
ident("04 S_b+S_c", (q_(a,b,c)-2*c*a)/(c*a*q_(a,b,c))+(q_(a,b,c)-2*a*b)/(a*b*q_(a,b,c)) - (q_(a,b,c)*(b+c)-4*a*b*c)/(a*b*c*q_(a,b,c)))
true("04 k=4 best (t large)", all((2*(T-1)**2/T)/((T-1)**2/(2*T+1)) > 4 for T in [10,100,1e4]) and abs((2*(1e6-1)**2/1e6)/((1e6-1)**2/(2e6+1))-4)<1e-5)
# 05 test bed
Y3 = norm_sum(pos3(), 3)
chk("05", lambda a,b,c: 1/a+1/b+1/c+6-3*q_(a,b,c), Y3)
ident("05 two-equal", (6*t-3*t**2)/(t**2*(3-2*t))+6-3*(6*t-3*t**2) - 3*(t-1)**2*(2+9*t-6*t**2)/(t*(3-2*t)))
Y30 = norm_sum(nonneg3(), 3)
# 06 (new): q=3 => a^2+b^2+c^2+3abc>=6
Q3 = nonneg3(); Q3 = Q3*np.sqrt(3/(Q3[:,0]*Q3[:,1]+Q3[:,1]*Q3[:,2]+Q3[:,2]*Q3[:,0]+1e-300))[:,None]
Q3 = Q3[np.isfinite(Q3).all(1)]
chk("06", lambda a,b,c: S2(a,b,c)+3*a*b*c-6, Q3)
ident("06 two-equal", 4*t**2*(((3*t**2+3)/(2*t))**2+3*t*(3-t**2)/2-12) - 3*(t-1)**2*(2*t+1)*(3-t**2))
close("06 eq (1,1,1)", 3+3-6, 0); close("06 eq (r3,r3,0)", 6+0-6, 0); close("06 (r3,r3,0) has q=3", 3**0.5*3**0.5, 3)
# 07 (new): p=3 => 1/a+1/b+1/c+abc>=4
Y3b = norm_sum(pos3(), 3)
chk("07", lambda a,b,c: 1/a+1/b+1/c+a*b*c-4, Y3b)
true("07 q>=3r^2 (monotone)", (q_(*Y3b.T) - 3*(np.prod(Y3b,1))**2).min() >= -1e-12)
ident("07 two-equal", 3*(2-t)/(t*(3-2*t))+t**2*(3-2*t)-4 - (t-1)**2*(4*t**3-4*t**2-3*t+6)/(t*(3-2*t)))
ident("07 q,r on a=b", q_(t,t,3-2*t) - 3*t*(2-t))
ident("07 bound", 4*t**3-4*t**2-3*t+6 - 4*t*(t-1)**2 - (4*t**2-7*t+6))
true("07 disc<0", 49-96 < 0)
# 08
Z = nonneg3(); Z = Z*np.sqrt(3/(Z**2).sum(1))[:,None]
chk("08", lambda a,b,c: 2-(q_(a,b,c)-a*b*c), Z)
ident("08 two-equal", (2-t**2)**2 - t**2*(3-2*t**2)*(2-t)**2 - 2*(t-1)**2*((t**2-t)**2+2+4*t-3*t**2))
tt = np.linspace(0, np.sqrt(1.5), 100001); true("08 cofactor>0", (2+4*tt-3*tt**2).min() > 0)
# 09 test bed
U = norm_prod(pos3())
chk("09", lambda a,b,c: S2(a,b,c)+6-3*(a+b+c), U)
true("09 false without constraint", 3*1.5**2+6 < 9*1.5)
ident("09 mixing step", (a**4+b**4-2*a**2*b**2) - 3*(a**2+b**2-2*a*b) - (a-b)**2*((a+b)**2-3))   # a,b -> sqrt a, sqrt b
ident("09 polynomial", 2*s**6-6*s**5+6*s**4-3*s**2+1 - (s-1)**2*(2*s**3*(s-1)+2*s+1))
# 10
chk("10", lambda a,b,c: R(81,16)-(a*a*b*b+b*b*c*c+c*c*a*a), Y30)
tm = (a+b)/2
ident("10 mixing", (tm**4+2*c**2*tm**2) - (a**2*b**2+c**2*(a**2+b**2)) - (a-b)**2/4*(tm**2+a*b-2*c**2))
ident("10 one-var", R(81,16)-(9*t**4-24*t**3+18*t**2) - R(3,16)*(3-2*t)*(24*t**2*(t-1)+9+6*t-4*t**2))
close("10 equality", (1.5**2)**2, 81/16)
# 11
Y2 = norm_sum(nonneg3(), 2)
F11 = lambda a,b,c: (a*a-a*b+b*b)*(b*b-b*c+c*c)*(c*c-c*a+a*a)
chk("11", lambda a,b,c: R(256,243)-F11(a,b,c), Y2)
close("11 max at (4/3,2/3,0)", F11(4/3,2/3,0), 256/243)
true("11 not at (1,1,0)", F11(1,1,0) < 256/243)
ident("11 AM-GM split", x**2*(4-3*x) - R(4,9)*(3*x/2)**2*(4-3*x))
# 12 test bed (n=2..7)
for n in range(2, 8):
    V = rng.standard_normal((100000, n)); V -= V.mean(1, keepdims=True); V /= np.sqrt((V**2).sum(1, keepdims=True))
    bound = (n-2)/np.sqrt(n*(n-1))
    true(f"12 n={n} sum x^3 <= bound", (V**3).sum(1).max() <= bound + 1e-9)
    v = 1/np.sqrt(n*(n-1)); w = (n-1)*v; cfg = np.array([-v]*(n-1)+[w])
    close(f"12 n={n} attained", (cfg**3).sum(), bound); close(f"12 n={n} max x^2", w*w, (n-1)/n)
vv, ww, nn = sp.symbols('v w n', positive=True)
ident("12 cubic expansion", (x+vv)**2*(x-ww) - (x**3+(2*vv-ww)*x**2+(vv**2-2*vv*ww)*x-vv**2*ww))
ident("12 sum", ((nn-1)*vv - 2*vv) + nn*vv**2*(nn-1)*vv - ((nn-3)*vv + vv*(nn*(nn-1)*vv**2)))
# 13
V = rng.standard_normal((200000, 3)); V -= V.mean(1, keepdims=True); V *= np.sqrt(6/(V**2).sum(1, keepdims=True))
true("13 xyz<=2", np.prod(V, 1).max() <= 2+1e-12); close("13 eq", (-1)*(-1)*2, 2)
ident("13 poly", (x+1)**2*(x-2) - (x**3-3*x-2))
# 14
V = rng.standard_normal((200000, 4)); V -= V.mean(1, keepdims=True); V *= np.sqrt(3/(V**2).sum(1, keepdims=True)); A = V+1.5
true("14 range", (A**3).sum(1).max() <= 30+1e-9 and (A**3).sum(1).min() >= 24-1e-9)
close("14 max", 1+1+1+27, 30); close("14 min", 8*3, 24); close("14 constraints", 1+1+1+9, 12)
ident("14 shift", (x+R(3,2))**3 - (x**3+R(9,2)*x**2+R(27,4)*x+R(27,8)))
# 15 (new): x_i>=-1, sum 0, sum sq n => sum cubes >= 0
ident("15 poly", (x-1)**2*(x+1) - (x**3-x**2-x+1))
for n in [2,3,4,5,6,9]:
    W = rng.uniform(-1, 4, (400000, n)); W -= W.mean(1, keepdims=True)
    W *= np.sqrt(n/(W**2).sum(1, keepdims=True)); W = W[(W >= -1).all(1)]
    true(f"15 n={n} ({len(W)} pts)", len(W) > 100 and (W**3).sum(1).min() >= -1e-9)
close("15 equality n=4", sum(v**3 for v in [-1,-1,1,1]), 0)
r3 = 3**0.5; e3 = [-1, (1+r3)/2, (1-r3)/2]
close("15 n=3 feasible sum", sum(e3), 0); close("15 n=3 feasible sq", sum(v*v for v in e3), 3); true("15 n=3 >=-1", min(e3) >= -1)
cx = [-2**0.5, 2**-0.5, 2**-0.5]
close("15 cex sum", sum(cx), 0); close("15 cex sq", sum(v*v for v in cx), 3); close("15 cex cubes", sum(v**3 for v in cx), -3/2**0.5)
# 16 (new): a+b+c+d=4, sum sq 7 => -1/2<=d<=5/2
ident("16 CS quadratic", 3*(7-x**2)-(4-x)**2 - (-(2*x-5)*(2*x+1)))
for dd, aa in [(2.5, 0.5), (-0.5, 1.5)]:
    close(f"16 d={dd} sum", 3*aa+dd, 4); close(f"16 d={dd} sq", 3*aa*aa+dd*dd, 7)
V = rng.standard_normal((300000, 4)); V -= V.mean(1, keepdims=True); V *= np.sqrt(3/(V**2).sum(1, keepdims=True)); V += 1
true("16 range sampled", V[:,3].max() <= 2.5+1e-9 and V[:,3].min() >= -0.5-1e-9)
# 17
chk("17 k=1", lambda a,b,c: a**3+b**3+c**3-3*a*b*c-(P_(a,b,c)-8*a*b*c), X0)
ident("17 SOS", a**3+b**3+c**3-3*a*b*c-(P_(a,b,c)-8*a*b*c) - sum((u-v)**2*(u+v-z)/2 for u,v,z in [(a,b,c),(b,c,a),(c,a,b)]))
true("17 k>1 fails at (1,1,0)", 2 < 1.01*2)
# 18 (new): p=3 => (1+ab)(1+bc)(1+ca)<=8
chk("18", lambda a,b,c: 8-(1+a*b)*(1+b*c)*(1+c*a), Y30)
ident("18 pqr", (1+a*b)*(1+b*c)*(1+c*a) - (1+q_(a,b,c)+(a+b+c)*a*b*c+(a*b*c)**2))
ident("18 two-equal", 8-(1+t**2)*(1+3*t-2*t**2)**2 - (t-1)**2*(7+8*t+3*t**2+4*t**3-4*t**4))
ident("18 (1+t(3-2t))", 1+t*(3-2*t) - (1+3*t-2*t**2))
tt = np.linspace(0, 1.5, 100001); true("18 bracket bound", ((7+8*tt+3*tt**2+4*tt**3-4*tt**4) - (7+8*tt)).min() >= -1e-12)
# 19 decoy
chk("19", lambda a,b,c: nes(a,b,c)-S2(a,b,c)/q_(a,b,c), X0)
ident("19 identity", nes(a,b,c)-S2(a,b,c)/q_(a,b,c) - a*b*c/q_(a,b,c)*(1/(b+c)+1/(c+a)+1/(a+b)))
close("19 equality (2,1,0)", nes(2,1,0), 2.5)
# 20 decoy
F20 = lambda a,b,c: (1+a*a)*(1+b*b)*(1+c*c)
chk("20", lambda a,b,c: F20(a,b,c)-R(125,16), Y30)
true("20 decoy: (1/2,1/2,2) below 8", F20(.5,.5,2) < 8); close("20 min", F20(.5,.5,2), 125/16)
ident("20 one-var", (1+t**2)**2*(1+(3-2*t)**2)-R(125,16) - (2*t-1)**2/16*(16*t**2*(t-1)**2+20*t**2-52*t+35))
true("20 discriminant", 52**2-4*20*35 < 0)
ident("20 pqr identity", F20(a,b,c) - ((1-q_(a,b,c))**2+(a+b+c-a*b*c)**2))
# 21
chk("21", lambda a,b,c: nes(a,b,c)-1.5-2*(S2(a,b,c)-q_(a,b,c))/(a+b+c)**2, X0)
ident("21 pqr nesbitt", nes(a,b,c) - ((a+b+c)**3-2*(a+b+c)*q_(a,b,c)+3*a*b*c)/((a+b+c)*q_(a,b,c)-a*b*c))
ident("21 zero case", (1-2*q)/q-(R(7,2)-6*q) - (4*q-1)*(3*q-2)/(2*q))
ident("21 two-equal", nes(t,t,1-2*t)-R(3,2)-2*(S2(t,t,1-2*t)-q_(t,t,1-2*t)) - (2*t-1)**2*(3*t-1)**2/(2*t*(1-t)))
true("21 k>2 fails", nes(1,1,0)-1.5 < 2.01*0.25)
# Olympiad problems
# o1 ISL 2006 A4
for n in [2, 3, 4, 6]:
    An = pos(n, N//4)
    def o1(*c):
        A = np.column_stack(c); S = A.sum(1); L = 0; Q = 0
        for i in range(n):
            for j in range(i+1, n):
                L = L + A[:,i]*A[:,j]/(A[:,i]+A[:,j]); Q = Q + A[:,i]*A[:,j]
        return n/(2*S)*Q - L
    chk(f"o1 ISL2006A4 n={n}", o1, An)
ident("o1 term SOS", a*b/(a+b) - ((a+b)/4 - (a-b)**2/(4*(a+b))))
ident("o1 n=3 SOS form", 3/(2*(a+b+c))*(a*b+b*c+c*a) - (a*b/(a+b)+b*c/(b+c)+c*a/(c+a))
      - R(1,4)*((a-b)**2*(1/(a+b)-1/(a+b+c)) + (b-c)**2*(1/(b+c)-1/(a+b+c)) + (c-a)**2*(1/(c+a)-1/(a+b+c))))
# o2 Balkan 2005
bal = lambda a,b,c: a*a/b+b*b/c+c*c/a-(a+b+c)-4*(a-b)**2/(a+b+c)
chk("o2 Balkan2005", bal, X)
ident("o2 SOS", a**2/b+b**2/c+c**2/a-(a+b+c) - ((a-b)**2/b+(b-c)**2/c+(c-a)**2/a))
ph = (np.sqrt(5)-1)/2
close("o2 equality golden", bal(ph**2, 1.0, ph), 0); close("o2 equality a=b=c", bal(2.0,2.0,2.0), 0)
close("o2 phi^2+phi=1", ph**2+ph, 1)
# o3 ISL 2009 A2 : sample a,b>0, solve for c from 1/a+1/b+1/c=a+b+c
A2 = np.exp(rng.uniform(-3, 3, (N, 2))); A2[:N//5] = 1+0.05*rng.standard_normal((N//5, 2))
aa, bb = np.abs(A2[:,0]), np.abs(A2[:,1]); k = 1/aa+1/bb-aa-bb    # c - 1/c = k  ->  c^2 - k c - 1 = 0
cc = (k+np.sqrt(k*k+4))/2
true("o3 constraint holds", np.max(np.abs(1/aa+1/bb+1/cc-aa-bb-cc)) < 1e-6)
v = 1/(2*aa+bb+cc)**2+1/(2*bb+cc+aa)**2+1/(2*cc+aa+bb)**2
true("o3 ISL2009A2 <= 3/16", v.max() <= 3/16+1e-12, f"max={v.max():.8f}")
close("o3 equality", 3/16, 3/(4*4))
ident("o3 sum of term bounds", 1/(4*(a+b)*(a+c))+1/(4*(b+c)*(b+a))+1/(4*(c+a)*(c+b)) - (a+b+c)/(2*(a+b)*(b+c)*(c+a)))
ident("o3 (a+b)(b+c)(c+a)=pq-r", (a+b)*(b+c)*(c+a) - ((a+b+c)*(a*b+b*c+c*a)-a*b*c))
pp, rr = sp.symbols('pp rr', positive=True)
ident("o3 3r(p^2-1) split", 3*rr*(pp**2-1) - (3*pp*(pp*rr) - 3*rr))
# o4 Vietnam 1996: sample w,x,y >= 0, solve for z (constraint linear in z)
W = np.exp(rng.uniform(-4, 2, (N, 3))); W[:N//5] = 1+0.05*rng.standard_normal((N//5, 3)); W[N//5:N//4, 2] = 0
w_, x_, y_ = np.abs(W.T)
e2a = w_*x_+w_*y_+x_*y_; e3a = w_*x_*y_; s3 = w_+x_+y_
# 2(e2a + z s3) + e3a + z e2a = 16
z_ = (16-2*e2a-e3a)/(2*s3+e2a); ok = z_ >= 0
w_, x_, y_, z_ = w_[ok], x_[ok], y_[ok], z_[ok]
E1 = w_+x_+y_+z_; E2 = w_*x_+w_*y_+w_*z_+x_*y_+x_*z_+y_*z_
true("o4 constraint", np.max(np.abs(2*E2+w_*x_*y_+x_*y_*z_+y_*z_*w_+z_*w_*x_-16)) < 1e-8, f"{ok.sum()} samples")
true("o4 Vietnam1996", np.min(3*E1-2*E2) >= -1e-9, f"min={np.min(3*E1-2*E2):.3e}")
m_, s_, Y_, P_s = sp.symbols('m s Y P', real=True)
msol = sp.solve(sp.Eq(2*(m_+s_*Y_+P_s)+m_*Y_+s_*P_s, 16), m_)[0]
true("o4 f linear in s", sp.diff(3*(s_+Y_)-2*(msol+s_*Y_+P_s), s_, 2) == 0)
close("o4 k=2 value", 12*np.sqrt(2)-16, 6*np.sqrt(8)-2*8); true("o4 k=2 positive", 12*np.sqrt(2)-16 > 0)
t3 = [r for r in np.roots([1, 6, 0, -16]) if abs(r.imag) < 1e-12 and r.real > 0][0].real
true("o4 k=3 root < 3/2", t3 < 1.5 and 9*t3-6*t3*t3 > 0, f"t={t3:.6f}")
ident("o4 k=4 factor", t**3+3*t**2-4 - (t-1)*(t+2)**2)
finish()
