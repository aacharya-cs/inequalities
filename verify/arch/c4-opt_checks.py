import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Section c4-opt (keys c4opt-NN)
x, y, z, h, u, Rr, r, L, w, V, a, b, c, d = sp.symbols('x y z h u R r L w V a b c d', positive=True)
R_ = sp.Rational
def grid_max(f, lo, hi, n=400001):
    t = np.linspace(lo, hi, n); return np.nanmax(f(t))
def grid_min(f, lo, hi, n=400001):
    t = np.linspace(lo, hi, n); return np.nanmin(f(t))
# 01 cone in sphere (R=1)
close("01 max volume", grid_max(lambda t: np.pi/3*t*t*(2-t), 1e-9, 2), 32*np.pi/81)
ident("01 split", h**2*(2*Rr-h) - 4*(h/2)*(h/2)*(2*Rr-h))
close("01 at h=4/3", np.pi/3*(4/3)**2*(2-4/3), 32*np.pi/81); close("01 fraction", (32/81)/(4/3), 8/27)
close("01 slant variant h=L/sqrt3", grid_max(lambda t: t*(1-t*t), 0, 1), (1/np.sqrt(3))*(1-1/3))
# 02
close("02", grid_max(lambda t: t*t*(3-t), 0, 3), 4)
# 03
Xb = np.exp(rng.uniform(-3, 3, (300000, 2))); xb, yb = Xb.T; zb = 1/(xb*yb)
true("03 cost >= 6 cbrt2", (4*xb*yb+2*xb*zb+2*yb*zb).min() >= 6*2**(1/3)-1e-9)
x0 = 2**(-1/3); close("03 attained", 4*x0*x0+4*x0*(2*x0), 6*2**(1/3))
# 04
S = norm_sq(pos3(), 1)
true("04 xy^2z<=1/8", (S[:,0]*S[:,1]**2*S[:,2]).max() <= 1/8+1e-12); close("04 attained", 0.5*0.5*0.5, 1/8)
# 05
f5 = x**2+2*x*y+3*y**2-4*x-2*y+5
ident("05 squares", f5 - ((x+y-2)**2+2*(y+R_(1,2))**2+R_(1,2)))
P2 = reals(2); chk("05 >= 1/2", lambda x,y: x*x+2*x*y+3*y*y-4*x-2*y+5-0.5, P2)
close("05 attained", float(f5.subs({x:R_(5,2), y:-R_(1,2)})), 0.5)
ident("05 variation y^2", x**2+2*x*y+y**2-4*x-2*y+5 - ((x+y-2)**2+2*y+1))
true("05 variation 1/2 y^2 indefinite", 1*0.5-1 < 0)
# 06
ident("06", x**2+y**2+1-x*y-x-y - R_(1,2)*((x-y)**2+(x-1)**2+(y-1)**2))
# 07
K = sp.sqrt(5)-1; phi = (1+sp.sqrt(5))/2
Q = a**2+b**2+c**2+d**2-K*(a*b+b*c+c*d)
ident("07 decomposition", Q - ((a-K*b/2)**2+(K/2)*(b-c)**2+(1-K/2)*(c-phi*d)**2))
ident("07 K^2/4 = 1-K/2", K**2/4-(1-K/2)); ident("07 K/(2-K)=phi", K/(2-K)-phi)
ident("07 vanishing point", Q.subs({a:1,b:phi,c:phi,d:1}))
M = np.array([[1,-.5,0,0],[-.5,1,-.5,0],[0,-.5,1,-.5],[0,0,-.5,1]])
close("07 best k = 2/lambda_max(path)", 2/np.linalg.eigvalsh(M*0+np.array([[0,1,0,0],[1,0,1,0],[0,1,0,1],[0,0,1,0]])).max(), float(K))
ident("07 three variables", a**2+b**2+c**2-sp.sqrt(2)*(a*b+b*c) - ((a-b/sp.sqrt(2))**2+(c-b/sp.sqrt(2))**2))
# 08 viewing angle (a=1, h=2)
A_, H_ = 1.0, 2.0
th = lambda t: np.arctan((A_+H_)/t)-np.arctan(A_/t)
close("08 best x", np.linspace(1e-3, 20, 400001)[np.argmax(th(np.linspace(1e-3, 20, 400001)))], np.sqrt(A_*(A_+H_)), tol=1e-4)
close("08 max tan", np.tan(grid_max(th, 1e-3, 20)), H_/(2*np.sqrt(A_*(A_+H_))))
aa, hh, xx = sp.symbols('a h x', positive=True)
ident("08 tan formula", ((aa+hh)/xx-aa/xx)/(1+(aa+hh)*aa/xx**2) - hh/(xx+aa*(aa+hh)/xx))
# 09
close("09", grid_max(lambda t: (t-1)/(t*t+3), -50, 50, 2000001), 1/6); ident("09 shift", ((u+1)**2+3)/u - (u+4/u+2))
# 10 cone about sphere (r=1)
close("10 min", grid_min(lambda H: np.pi/3*H*H/(H-2), 2+1e-6, 60, 2000001), 8*np.pi/3)
HH = sp.symbols('H', positive=True); RR2 = r**2*HH/(HH-2*r)
ident("10 incircle relation", r**2*(RR2+HH**2) - RR2*(HH-r)**2)
ident("10 shift", (u+2*r)**2/u - (u+4*r**2/u+4*r))
true("10 tangency check H=4,R=sqrt2", abs(np.sqrt(2)*4/(np.sqrt(2)+np.sqrt(2+16)) - 1) < 1e-12)
# 11
E = rng.standard_normal((300000, 3)); E /= np.sqrt(E[:,0]**2+4*E[:,1]**2+9*E[:,2]**2)[:,None]
true("11 max 7/6", E.sum(1).max() <= 7/6+1e-12)
pt = np.array([6/7, 3/14, 2/21]); close("11 constraint", pt[0]**2+4*pt[1]**2+9*pt[2]**2, 1); close("11 value", pt.sum(), 7/6)
# 12
tt = np.linspace(0, 2*np.pi, 400001); close("12", (2*np.sqrt(18)*np.cos(tt)+3*np.sqrt(8)*np.sin(tt)).max(), 12)
close("12 point", 4*9+9*4, 72)
# 13
ident("13", x**2+x*y+y**2 - (R_(3,4)*(x+y)**2+R_(1,4)*(x-y)**2))
# direct: x=(s+t)/2, y=(s-t)/2 with 3/4 s^2+1/4 t^2=3
s_ = 2*np.cos(tt); t_ = np.sqrt(12)*np.sin(tt); xq = (s_+t_)/2; yq = (s_-t_)/2
true("13 constraint param", np.allclose(xq**2+xq*yq+yq**2, 3)); close("13 max x+y", (xq+yq).max(), 2)
# 14
G = rng.standard_normal((300000, 3)); G -= G.mean(1, keepdims=True); G /= np.sqrt((G**2).sum(1, keepdims=True))
G *= rng.uniform(0, 1, (300000, 1))
true("14 max sqrt2", (G[:,0]+2*G[:,1]+3*G[:,2]).max() <= np.sqrt(2)+1e-12)
close("14 attained", -1/np.sqrt(2)+3/np.sqrt(2), np.sqrt(2))
# 15 can with h<=rho (V=1)
rho0 = (1/np.pi)**(1/3)
close("15 min", grid_min(lambda p: 2*np.pi*p*p+2/p, rho0, 10), 4*(np.pi)**(1/3))
true("15 unconstrained optimum excluded", (1/(2*np.pi))**(1/3) < rho0)
true("15 AM-GM bracket", grid_min(lambda p: np.pi*p*p+2/p - 3*(np.pi)**(1/3), 1e-3, 10) >= -1e-9)
# 16
close("16", grid_min(lambda t: t*t+16/t, 3, 100), 43/3); true("16 AM-GM point outside", 2 < 3)
close("16 bracket min", 9+9+9, 27); chk("16 bracket", lambda t: t*t+54/t-27, np.abs(reals(1))+3)
# 17 (L=10, w=3)
close("17", grid_max(lambda y: y*(10-y)/2, 0, 3), 3*7/2)
ident("17 factor", w*(L-w)/2 - y*(L-y)/2 - (w-y)*(L-w-y)/2)
# 18
close("18", grid_max(lambda t: t/(t*t+t+4), 1e-9, 100), 1/5)
# 19 (R=1)
close("19", grid_max(lambda t: np.pi*t*(1-t*t/4), 0, 2), 4*np.pi/(3*np.sqrt(3)))
close("19 h", np.linspace(0,2,400001)[np.argmax(np.pi*np.linspace(0,2,400001)*(1-np.linspace(0,2,400001)**2/4))], 2/np.sqrt(3), tol=1e-4)
# 20 decoy
close("20 min", grid_min(lambda bb: 1/(1-2*bb)+1/bb, 1e-6, 0.5-1e-6, 2000001), 3+2*np.sqrt(2))
true("20 chained bound not attained", 4*np.sqrt(2) < 3+2*np.sqrt(2))
close("20 point", 1/(np.sqrt(2)-1)+1/((2-np.sqrt(2))/2), 3+2*np.sqrt(2)); close("20 constraint", np.sqrt(2)-1+(2-np.sqrt(2)), 1)
# 21
T = pos3(); T = T*rng.uniform(0, 1.5, (T.shape[0], 1))/T.sum(1, keepdims=True)
true("21 >= 15/2", (T.sum(1)+(1/T).sum(1)).min() >= 7.5-1e-9); close("21 attained", 1.5+6, 7.5)
# Olympiad problems
# o1 ISL 2010 A3 : random feasible points (scale down to feasibility) never beat 25/2
best = 0
for trial in range(4000):
    xs = rng.uniform(0, 1, 100)**rng.uniform(0.2, 3)
    if trial % 3 == 0: xs[1::2] *= rng.uniform(0, 0.1)
    tr = xs + np.roll(xs, -1) + np.roll(xs, -2); xs = xs/tr.max()
    best = max(best, (xs*np.roll(xs, -2)).sum())
true("o1 ISL2010A3 samples <= 25/2", best <= 12.5+1e-9, f"best={best:.4f}")
xs = np.array([0.5 if i % 2 == 0 else 0 for i in range(100)])
true("o1 extremal feasible", (xs+np.roll(xs, -1)+np.roll(xs, -2)).max() <= 1+1e-12)
close("o1 extremal value", (xs*np.roll(xs, -2)).sum(), 12.5)
chk("o1 u(1-u)<=1/4", lambda u, v, w: 0.25-u*(1-u), rng.uniform(0, 1, (N, 3)))
# o2 ISL 2020 A3 : sample a,b,c>0, solve the constraint (linear in d)
Z = np.exp(rng.uniform(-3, 3, (N, 3))); a_, b_, c_ = Z.T
# (a+c)(b+d) = ac + bd  ->  d(a+c-b) = ac - b(a+c)
den = a_+c_-b_; d_ = (a_*c_-b_*(a_+c_))/den; ok = (d_ > 0) & (np.abs(den) > 1e-9)
a_, b_, c_, d_ = a_[ok], b_[ok], c_[ok], d_[ok]
true("o2 constraint", np.max(np.abs((a_+c_)*(b_+d_)-a_*c_-b_*d_)/(a_*c_+b_*d_)) < 1e-8, f"{ok.sum()} samples")
val = a_/b_+b_/c_+c_/d_+d_/a_
true("o2 ISL2020A3 >= 8", val.min() >= 8-1e-9, f"min={val.min():.6f}")
aa = 2+np.sqrt(3); close("o2 equality constraint", (2*aa)*2, aa*aa+1); close("o2 equality value", 2*(aa+1/aa), 8)
# o3 ISL 2018 A7
Xd = rng.dirichlet([1, 1, 1, 1], N)*100; Xd[:N//5] = np.abs(np.array([49, 1, 49, 1])+rng.normal(0, 1, (N//5, 4)))
Xd[:N//5] *= 100/Xd[:N//5].sum(1, keepdims=True)
S7 = lambda A: sum(np.cbrt(A[:, i]/(A[:, (i+1) % 4]+7)) for i in range(4))
true("o3 ISL2018A7 <= 8/cbrt7", S7(Xd).max() <= 8/np.cbrt(7)+1e-12, f"max={S7(Xd).max():.6f}")
close("o3 attained", S7(np.array([[49.0, 1, 49, 1]]))[0], 8/np.cbrt(7))
U2 = rng.uniform(0, 100, (N, 2)); U2[:N//10] = np.abs(np.array([49, 1])+rng.normal(0, 0.5, (N//10, 2)))
chk("o3 two-term lemma", lambda u, v: np.cbrt((u+v+14)/7)-np.cbrt(u/(v+7))-np.cbrt(v/(u+7)), U2)
close("o3 lemma tight at (49,1)", np.cbrt(49/8)+np.cbrt(1/56), np.cbrt(64/7))
close("o3 symmetric point", 4*np.cbrt(25/32), 3.6840, tol=1e-4)
finish()
