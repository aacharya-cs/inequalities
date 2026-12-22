import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of Schur's inequality (section c2-schur)
a, b, c = sp.symbols('a b c', real=True)
P, Q, R = a+b+c, a*b+b*c+c*a, a*b*c
S1 = a*(a-b)*(a-c) + b*(b-a)*(b-c) + c*(c-a)*(c-b)
S2 = a**2*(a-b)*(a-c) + b**2*(b-a)*(b-c) + c**2*(c-a)*(c-b)
T  = a*b*(a-b)**2 + b*c*(b-c)**2 + c*a*(c-a)**2
X3 = nonneg3()
def bnd(X, s):  # sum-normalised non-negative samples incl. boundary
    return norm_sum(X, s)
pts = lambda *v: np.array(v, dtype=float)

# T01: sum 2, k = 9/4
ident("T01 homogenised = Schur/4", P*(P**2-2*Q)/2 + sp.Rational(9,4)*R - P**3/4 - S1/4)
ident("T01 cubic forms vanishing at both points", sp.expand((a**3+b**3+c**3) - (a**2*(b+c)+b**2*(c+a)+c**2*(a+b)) + 3*R - S1))
chk("T01 k=9/4", lambda x,y,z: x*x+y*y+z*z+2.25*x*y*z-2, bnd(X3, 2))
close("T01 centre forces k=9/4", 27*(2-4/3)/8, 9/4)
true("T01 k<9/4 fails at centre", 4/3+2.2*8/27 < 2)
# T02
f02 = b**2*c**2*(a-b)*(a-c) + c**2*a**2*(b-c)*(b-a) + a**2*b**2*(c-a)*(c-b)
ident("T02 reciprocal Schur", (S1.subs({a:1/a, b:1/b, c:1/c}, simultaneous=True))*a**3*b**3*c**3 - f02)
chk("T02", sp.lambdify((a,b,c), f02), X3)
ident("T02 c=0 value", f02.subs(c,0) - a**3*b**3)
# T03
chk("T03 abc=1", lambda x,y,z: x**3+y**3+z**3+3-(x+y)/z-(y+z)/x-(z+x)/y, norm_prod(pos3()))
# T04 triangle, perimeter 2: 5q >= 4 + 9abc
TR2 = norm_sum(triangles(), 2)
chk("T04 triangle p=2", lambda a,b,c: 5*(a*b+b*c+c*a) - 4 - 9*a*b*c, TR2)
x, y, z = sp.symbols('x y z', positive=True)
ident("T04 Ravi xy+yz+zx", sp.expand(((1-a)*(1-b)+(1-b)*(1-c)+(1-c)*(1-a)).subs(c, 2-a-b) - ((a*b+b*c+c*a)-1).subs(c, 2-a-b)))
ident("T04 Ravi xyz", sp.expand(((1-a)*(1-b)*(1-c)).subs(c, 2-a-b) - ((a*b+b*c+c*a)-1-a*b*c).subs(c, 2-a-b)))
ident("T04 Schur p=1 form", sp.expand(1-4*(Q-1)+9*(Q-1-R) - (5*Q-4-9*R)))
close("T04 equilateral", 5*(4/3) - 4 - 9*(8/27), 0)
close("T04 degenerate (1/2,1/2,1)", 5*(0.25+0.5+0.5) - 4 - 9*0.25, 0)
close("T04 (2,0,0)", 5*0 - 4, -4); close("T04 (3/2,1/2,0)", 5*0.75 - 4, -0.25)

# T05
q_, r_ = sp.symbols('q r', positive=True)
ident("T05 algebra", (4*q_-9)/3 + 12/q_ - 5 - 4*(q_-3)**2/(3*q_))
X = bnd(X3, 3); X = X[(X[:,0]*X[:,1]+X[:,1]*X[:,2]+X[:,2]*X[:,0]) > 1e-9]
chk("T05", lambda x,y,z: x*y*z + 12/(x*y+y*z+z*x) - 5, X)
chk("Schur pqr bound p=3", lambda x,y,z: x*y*z - (4*(x*y+y*z+z*x)-9)/3, X)
v = (1.25, 1.25, 0.5); qv = v[0]*v[1]+v[1]*v[2]+v[2]*v[0]
close("T05 k=9 counterexample value", v[0]*v[1]*v[2] + 9/qv, 3.98125)
_t = np.linspace(1e-4, 1.4999, 200001); _q = 2*_t*(3-2*_t)+_t*_t; _r = _t*_t*(3-2*_t); _m = _q < 3-1e-9
close("T05 numerical threshold near 9.85 (two-equal line)", ((1-_r)*3*_q/(3-_q))[_m].max(), 9.846, 1e-3)
true("T05 k=9 false", v[0]*v[1]*v[2] + 9/qv < 4)
t = np.linspace(1e-4, 1.5, 400001); Xl = np.column_stack([t, t, 3-2*t])
Xr = np.vstack([X, Xl]); qq = Xr[:,0]*Xr[:,1]+Xr[:,1]*Xr[:,2]+Xr[:,2]*Xr[:,0]; rr = Xr.prod(1); m = qq < 3-1e-7
kstar = (3*qq[m]*(1-rr[m])/(3-qq[m])).max()
true("T05 threshold in (9, 10.5), about 9.85", 9 < kstar < 10.5 and abs(kstar-9.85) < 0.01, f"k*={kstar:.4f}")
for k in (12, 15):
    chk(f"T05 variation k={k}", lambda x,y,z,k=k: x*y*z + k/(x*y+y*z+z*x) - 1 - k/3, X)
# T06
chk("T06 3abc+6 >= q^2", lambda x,y,z: 3*x*y*z + 6 - (x*y+y*z+z*x)**2, bnd(X3, 3))
ident("T06 factor", 4*q_ - 9 + 6 - q_**2 - (q_-1)*(3-q_))
true("T06 small q", (9/4)**2 < 6)
# T07 q = 3
def norm_q(X, s):
    qq = X[:,0]*X[:,1]+X[:,1]*X[:,2]+X[:,2]*X[:,0]; return X*np.sqrt(s/qq)[:,None]
Xq = norm_q(X3[(X3>0).sum(1)>=2], 3)
chk("T07", lambda x,y,z: (x+y+z)**2 + 3*x*y*z - 12, Xq)
p_ = sp.symbols('p', positive=True)
ident("T07 factor", p_**2 - 12 + (12*p_-p_**3)/3 - (p_-3)*(12-p_**2)/3)
close("T07 equality sqrt3", (2*math.sqrt(3))**2, 12)
# T08
xs = sp.symbols('xs'); X8 = X3[(X3>0).sum(1)>=2]
f08 = lambda x,y,z: (x/(y+z))**2+(y/(z+x))**2+(z/(x+y))**2 + 10*x*y*z/((x+y)*(y+z)*(z+x)) - 2
chk("T08", f08, X8)
xa, ya, za = a/(b+c), b/(c+a), c/(a+b)
ident("T08 identity xy+yz+zx+2xyz=1", xa*ya+ya*za+za*xa+2*xa*ya*za - 1)
ident("T08 factor", (p_**2-4) + 14*p_*(4-p_**2)/(8*p_+9) - (4-p_**2)*(6*p_-9)/(8*p_+9))
close("T08 at (1,1,0)", f08(1.0,1.0,0.0), 0); close("T08 at centre", f08(1.0,1.0,1.0), 0)
# T09
ident("T09 pS1 - S2 = T", P*S1 - S2 - T)
ident("T09 2 S2 = sum squares", 2*S2 - ((a-b)**2*(a+b-c)**2 + (b-c)**2*(b+c-a)**2 + (c-a)**2*(c+a-b)**2))
ident("T09 S2 pqr", S2 - (P**4 - 5*P**2*Q + 4*Q**2 + 6*P*R))
ident("T09 T pqr", T - (P**2*Q - 4*Q**2 + 3*P*R))
close("T09 T at (2,1,0)", T.subs({a:2,b:1,c:0}), 2)
chk("T09", lambda x,y,z: 1 + 4*(x*y+y*z+z*x)**2 + 6*x*y*z - 5*(x*y+y*z+z*x), bnd(X3, 1))
Xre = reals(); Xre = Xre[np.abs(Xre.sum(1)) > 1e-2]; Xre = Xre / Xre.sum(1, keepdims=True)
chk("T09 all reals with sum 1", lambda x,y,z: 1 + 4*(x*y+y*z+z*x)**2 + 6*x*y*z - 5*(x*y+y*z+z*x), Xre)
chk("T09 r-bound comparison", lambda qv: (4*qv-1)*(1-qv)/6 - (4*qv-1)/9, np.linspace(0.25, 1/3, 1001)[:,None])
# T10
ident("T10 identity", a**4+b**4+c**4 + R*P - 2*(a*a*b*b+b*b*c*c+c*c*a*a) - P*S1)
chk("T10", lambda x,y,z: x**4+y**4+z**4 + x*y*z*(x+y+z) - 2*(x*x*y*y+y*y*z*z+z*z*x*x), X3)
true("T10 fails for (1,1,-1)", 3 - 1 < 6)
chk("T10 t=2 Schur for reals", sp.lambdify((a,b,c), S2), reals())
# T11
ident("T11 t=2 bound p=3", (4*q_-9)*(9-q_) - (-4*q_**2 + 45*q_ - 81))
ident("T11 factor", (4*q_-9)*(9-q_)/18 + sp.Rational(21,2)/q_ - sp.Rational(9,2) - (q_-3)**2*(21-4*q_)/(18*q_))
ident("T11 t=1 route", (4*q_-9)/3 + sp.Rational(21,2)/q_ - sp.Rational(9,2) - (q_-3)*(8*q_-21)/(6*q_))
chk("T11", lambda x,y,z: x*y*z + 21/(2*(x*y+y*z+z*x)) - 4.5, X)
true("T11 t=1 route negative at q=2.8", (2.8-3)*(8*2.8-21) < 0)
ident("t=2 bound general p", sp.expand((5*p_**2*q_ - 4*q_**2 - p_**4) - (4*q_-p_**2)*(p_**2-q_)))
# T12, T19
chk("T12", lambda x,y,z: x**3+y**3+z**3+3*x*y*z - 2*((x*y)**1.5+(y*z)**1.5+(z*x)**1.5), X3)
close("T12 at (1,1,0)", 2 - 2*1, 0)
for tt in (1.0, 1.5, 2.0, 3.7):
    chk(f"T19 t={tt}", lambda x,y,z,tt=tt: x**(tt+2)+y**(tt+2)+z**(tt+2) + x*y*z*(x**(tt-1)+y**(tt-1)+z**(tt-1))
        - 2*((x*y)**(1+tt/2)+(y*z)**(1+tt/2)+(z*x)**(1+tt/2)), X3)
# T13, T14
chk("T13", lambda x,y,z: x*x+y*y+z*z+(x*y*z)**2+2-2*(x*y+y*z+z*x), X3)
chk("T13 Schur on x^(2/3) + AM-GM", lambda x,y,z: x*x+y*y+z*z+3*(x*y*z)**(2/3)-2*(x*y+y*z+z*x), X3)
chk("T14", lambda x,y,z: x+y+z+3-2*(1/np.sqrt(x)+1/np.sqrt(y)+1/np.sqrt(z)), norm_prod(pos3()))
chk("T14 Schur on cube roots + AM-GM", lambda x,y,z: x+y+z+3*np.cbrt(x*y*z)-2*(np.sqrt(x*y)+np.sqrt(y*z)+np.sqrt(z*x)), X3)
# T15
ident("T15 cleared", ((a*a+b*b+c*c)/Q + 9*R/(P*Q) - 2)*P*Q - (P**3 - 4*P*Q + 9*R))
ident("T15 Schur pqr", S1 - (P**3 - 4*P*Q + 9*R))
chk("T15", lambda x,y,z: (x*x+y*y+z*z)/(x*y+y*z+z*x)+9*x*y*z/((x+y+z)*(x*y+y*z+z*x))-2, X8)
# T16 decoy
D16 = (a*a+b*b+c*c)*Q + 3*R*P - 2*Q**2
ident("T16 identity", D16 - T)
close("T16 equality at (1,0,0)", D16.subs({a:1,b:0,c:0}), 0)
close("T16 Schur t=2 at (1,0,0)", S2.subs({a:1,b:0,c:0}), 1)
close("T16 Schur t=1 at (1,0,0)", S1.subs({a:1,b:0,c:0}), 1)
chk("T16", sp.lambdify((a,b,c), D16), X3)
# T17
ident("T17 certificate", 8*(a**4+b**4+c**4) + 19*P*R - P**4 - 7*S2 - 3*T)
chk("T17 k=19/4", lambda x,y,z: x**4+y**4+z**4+4.75*x*y*z-2, bnd(X3, 2))
close("T17 centre", 27*(2-16/27)/8, 19/4)
# T18
ident("T18 lower", a**3-3*a**2+sp.Rational(8,3)*a - sp.Rational(16,27) - (a-sp.Rational(1,3))*(a-sp.Rational(4,3))**2)
ident("T18 upper", sp.Rational(20,27) - (a**3-3*a**2+sp.Rational(8,3)*a) - (sp.Rational(5,3)-a)*(a-sp.Rational(2,3))**2)
ident("T18 range of a", sp.expand((3-a)**2 - 4*(sp.Rational(8,3)-a*(3-a)) + (3*a-1)*(3*a-5)/3))
close("T18 Schur bound", (4*8/3-9)/3, 5/9)
close("T18 min value", (4/3)**2*(1/3), 16/27); close("T18 max value", (2/3)**2*(5/3), 20/27)
close("T18 min point q", 2*(4/3)*(1/3)+(4/3)**2, 8/3); close("T18 max point q", 2*(2/3)*(5/3)+(2/3)**2, 8/3)
# brute force range for T18
th = np.linspace(0, 2*np.pi, 200001)
# points with p=3, q=8/3: centre (1,1,1), radius^2 = sum (a-1)^2 = p^2-2q-3+... = 9-16/3-3 = 2/3
u1 = np.array([1,-1,0])/math.sqrt(2); u2 = np.array([1,1,-2])/math.sqrt(6); rad = math.sqrt(2/3)
Pt = 1 + rad*(np.outer(np.cos(th), u1) + np.outer(np.sin(th), u2)); Pt = Pt[(Pt >= 0).all(1)]
close("T18 brute min", Pt.prod(1).min(), 16/27, 1e-5); close("T18 brute max", Pt.prod(1).max(), 20/27, 1e-5)
# Olympiad problems
q_, r_, u_ = sp.symbols('q r u', real=True)
# O2 Romania JBMO TST 2005
Xr = norm_sum(np.vstack([pos3(), pos(3)*np.array([1,1,1e-3])]), 3)
chk("O2 Romania2005", lambda x,y,z: (x*y*z)**2-(3-2*x)*(3-2*y)*(3-2*z), Xr)
ident("O2 expansion p=3", ((3-2*a)*(3-2*b)*(3-2*c) - (12*Q-27-8*R)).subs(c, 3-a-b))
ident("O2 deg-4 Schur pqr", S2 - (P**4-5*P**2*Q+4*Q**2+6*P*R))
Rq = u_*(27-u_)/72
ident("O2 R in u", ((4*q_-9)*(9-q_)/18).subs(q_, (u_+9)/4) - Rq)
ident("O2 remainder", Rq**2+8*Rq-3*u_ - u_**2*((27-u_)**2-576)/5184)
chk("O2 remainder >= 0 on (0,3]", lambda t: (t*(27-t)/72)**2+8*t*(27-t)/72-3*t, np.linspace(0,3,30001)[:,None])
ident("O2 t=1 route", (u_/3)**2+8*u_/3-3*u_ - u_*(u_-3)/9)
true("O2 t=1 route negative at u=1", (1/9+8/3-3) < 0)
close("O2 equality", 1-1, 0)
# O3 Iran 1996
f96 = lambda x,y,z: (x*y+y*z+z*x)*(1/(x+y)**2+1/(y+z)**2+1/(z+x)**2) - 9/4
chk("O3 Iran1996", f96, np.vstack([pos3(), pos(3)*np.array([1,1,1e-4]), pos(3)*np.array([1,1e-3,1e-3])]))
Fr_ = 4*q_*(1-q_)**2+16*q_*r_-9*(q_-r_)**2
xx, yy, zz = a+b, b+c, c+a
ident("O3 sum 1/x^2", (xx*yy+yy*zz+zz*xx)**2-2*xx*yy*zz*(xx+yy+zz) - ((P**2+Q)**2-4*P*(P*Q-R)))
ident("O3 xyz", xx*yy*zz - (P*Q-R))
ident("O3 claim at p=1", (q_*(((1+q_)**2-4*(q_-r_))) *4 - 9*(q_-r_)**2) - Fr_)
ident("O3 F(0)", Fr_.subs(r_,0) - q_*(1-4*q_)*(4-q_))
ident("O3 F(Schur)", Fr_.subs(r_,(4*q_-1)/9) - (3*q_-1)**2*(4*q_-1)/9)
ident("O3 F'", sp.diff(Fr_, r_) - (16*q_+18*(q_-r_)))
close("O3 limit (1,1,0)", 1*(0.25+1+1), 9/4)
finish()
