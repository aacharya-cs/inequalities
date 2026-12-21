"""Chapter 3 (Geometric Inequalities): checks for every identity, inequality, extremum and equality case
added in the enrichment. Run: python3 verify/ch3_checks.py   (must end with 0 failed)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from vlib import *

sq3 = math.sqrt(3)
N3 = 100_000

# ---------------------------------------------------------------- triangle data
def tri_data(T):
    a, b, c = T.T
    s = (a + b + c) / 2; x, y, z = s - a, s - b, s - c
    D = np.sqrt(s * x * y * z); r = D / s; R = a * b * c / (4 * D)
    A = np.arccos(np.clip((b*b + c*c - a*a) / (2*b*c), -1, 1))
    B = np.arccos(np.clip((c*c + a*a - b*b) / (2*c*a), -1, 1))
    C = math.pi - A - B
    # coordinates: A=(0,0), B=(c,0), C=(b cos A, b sin A)
    PA = np.zeros((len(a), 2)); PB = np.column_stack([c, 0*c]); PC = np.column_stack([b*np.cos(A), b*np.sin(A)])
    return dict(a=a, b=b, c=c, s=s, x=x, y=y, z=z, D=D, r=r, R=R, A=A, B=B, C=C, PA=PA, PB=PB, PC=PC)

def circumcentre(P1, P2, P3):
    ax, ay = P1.T; bx, by = P2.T; cx, cy = P3.T
    d = 2 * (ax*(by-cy) + bx*(cy-ay) + cx*(ay-by))
    ux = ((ax*ax+ay*ay)*(by-cy) + (bx*bx+by*by)*(cy-ay) + (cx*cx+cy*cy)*(ay-by)) / d
    uy = ((ax*ax+ay*ay)*(cx-bx) + (bx*bx+by*by)*(ax-cx) + (cx*cx+cy*cy)*(bx-ax)) / d
    return np.column_stack([ux, uy])

def nrm(V): return np.linalg.norm(V, axis=1)
def foot(P, U, W):
    d = W - U; t = ((P - U) * d).sum(1) / (d * d).sum(1); return U + t[:, None] * d
def area2(P, Q, S):
    return 0.5 * np.abs((Q-P)[:, 0]*(S-P)[:, 1] - (Q-P)[:, 1]*(S-P)[:, 0])

T = triangles(N3)
# discard extremely degenerate samples (keeps floating point honest)
d0 = tri_data(T); keep = (d0['r'] / d0['R'] > 1e-4); T = T[keep]
d = tri_data(T)
a, b, c, s, x, y, z, D, r, R = (d[k] for k in "a b c s x y z D r R".split())
A, B, C = d['A'], d['B'], d['C']
VA, VB, VC = d['PA'], d['PB'], d['PC']
O = circumcentre(VA, VB, VC); G = (VA + VB + VC) / 3; H = VA + VB + VC - 2 * O
I = (a[:, None]*VA + b[:, None]*VB + c[:, None]*VC) / (2*s[:, None])

def zero(name, v, scale, tol=1e-8):
    with np.errstate(all="ignore"):
        e = np.abs(np.asarray(v) / scale); e = e[np.isfinite(e)]
    true(name, e.size > 0 and e.max() < tol, f"max rel err {e.max():.2e}")

# ---------------------------------------------------------------- Section: identities
zero("Delta = r_a (s-a)", D - D/x * x, D)
zero("sum cos = 1 + r/R", np.cos(A)+np.cos(B)+np.cos(C) - 1 - r/R, 1)
zero("sum sin = s/R", np.sin(A)+np.sin(B)+np.sin(C) - s/R, 1)
zero("prod sin half = r/4R", np.sin(A/2)*np.sin(B/2)*np.sin(C/2) - r/(4*R), 1)
zero("tan half = r/(s-a)", np.tan(A/2) - r/x, r/x)
zero("sin^2 half = (s-b)(s-c)/bc", np.sin(A/2)**2 - y*z/(b*c), 1)
zero("cos^2 half = s(s-a)/bc", np.cos(A/2)**2 - s*x/(b*c), 1)
mask = np.abs(np.cos(A)*np.cos(B)*np.cos(C)) > 1e-3
zero("sum tan = prod tan", (np.tan(A)+np.tan(B)+np.tan(C) - np.tan(A)*np.tan(B)*np.tan(C))[mask],
     (1 + np.abs(np.tan(A)*np.tan(B)*np.tan(C)))[mask])
zero("sum cos^2 = 1 - 2 prod cos", np.cos(A)**2+np.cos(B)**2+np.cos(C)**2 - 1 + 2*np.cos(A)*np.cos(B)*np.cos(C), 1)
zero("cos sum = 1 + 4 prod sin half", np.cos(A)+np.cos(B)+np.cos(C) - 1 - 4*np.sin(A/2)*np.sin(B/2)*np.sin(C/2), 1)
zero("OI^2 = R^2 - 2Rr", nrm(O-I)**2 - (R*R - 2*R*r), R*R)
zero("OG^2 = R^2 - sum a^2/9", nrm(O-G)**2 - (R*R - (a*a+b*b+c*c)/9), R*R)
zero("H = A+B+C (O origin): AH perp BC", ((H-VA)*(VB-VC)).sum(1), R*R)
zero("OH^2 = 9R^2 - sum a^2", nrm(O-H)**2 - (9*R*R - (a*a+b*b+c*c)), R*R)
zero("AH^2 = 4R^2 - a^2", nrm(H-VA)**2 - (4*R*R - a*a), R*R)
zero("median m_a^2", nrm((VB+VC)/2 - VA)**2 - (2*b*b+2*c*c-a*a)/4, s*s)
# incentre-excentre lemma: L = arc midpoint of BC, LB = LI = 2R sin(A/2)
M = (VB + VC) / 2; u = M - O; u /= nrm(u)[:, None]
L1 = O + R[:, None]*u; L2 = O - R[:, None]*u
side = lambda P: np.sign((VC-VB)[:, 0]*(P-VB)[:, 1] - (VC-VB)[:, 1]*(P-VB)[:, 0])
L = np.where((side(L1) != side(VA))[:, None], L1, L2)
zero("LB = LI", nrm(L-VB) - nrm(L-I), R)
zero("LB = 2R sin(A/2)", nrm(L-VB) - 2*R*np.sin(A/2), R)
zero("AI = r/sin(A/2)", nrm(VA-I) - r/np.sin(A/2), R)
zero("AI*IL = 2Rr", nrm(VA-I)*nrm(L-I) - 2*R*r, R*R)
zero("exradius: dist(I_a,BC)=Delta/(s-a)",
     np.abs(((VC-VB)[:, 0]*((-a[:, None]*VA+b[:, None]*VB+c[:, None]*VC)/(2*x[:, None])-VB)[:, 1]
             - (VC-VB)[:, 1]*((-a[:, None]*VA+b[:, None]*VB+c[:, None]*VC)/(2*x[:, None])-VB)[:, 0]))/a - D/x, D/x)
zero("sum r_a = 4R + r", D/x + D/y + D/z - 4*R - r, R)
chk("sum r_a >= 9r", lambda v: v, np.column_stack([(D/x + D/y + D/z) / r - 9]))
zero("sum 1/r_a = 1/r", x/D + y/D + z/D - 1/r, 1/r)
zero("sum r_a r_b = s^2", (D/x)*(D/y) + (D/y)*(D/z) + (D/z)*(D/x) - s*s, s*s)
zero("sum tan half tan half = 1", np.tan(A/2)*np.tan(B/2)+np.tan(B/2)*np.tan(C/2)+np.tan(C/2)*np.tan(A/2) - 1, 1)
zero("sum sin^2 = 2 + 2 prod cos", np.sin(A)**2+np.sin(B)**2+np.sin(C)**2 - 2 - 2*np.cos(A)*np.cos(B)*np.cos(C), 1)
zero("sum a^3 = 2s(s^2-3r^2-6Rr)", a**3+b**3+c**3 - 2*s*(s*s - 3*r*r - 6*R*r), s**3)
zero("sum sin2A = 4 prod sin", np.sin(2*A)+np.sin(2*B)+np.sin(2*C) - 4*np.sin(A)*np.sin(B)*np.sin(C), 1)
zero("sum sin2A = 2rs/R^2", np.sin(2*A)+np.sin(2*B)+np.sin(2*C) - 2*r*s/R**2, 1)
chk("Ex sin2A sum <= sin sum", lambda v: v, np.column_stack([np.sin(A)+np.sin(B)+np.sin(C) - np.sin(2*A)-np.sin(2*B)-np.sin(2*C)]))
zero("h_a = 2R sinB sinC", 2*D/a - 2*R*np.sin(B)*np.sin(C), R)
zero("abc = 4Rrs", a*b*c - 4*R*r*s, s**3)
zero("xy+yz+zx = r^2+4Rr", x*y+y*z+z*x - r*r - 4*R*r, s*s)
zero("xyz = r^2 s", x*y*z - r*r*s, s**3)
zero("ab+bc+ca = s^2+r^2+4Rr", a*b+b*c+c*a - (s*s+r*r+4*R*r), s*s)

# ---------------------------------------------------------------- Section: some geometric inequalities
# IMO 1961 proof: a^2+b^2+c^2 = 2d^2 + 2h^2 + 3c^2/2 (C=(d,h), A=(-c/2,0), B=(c/2,0))
cs, dd, hh = sp.symbols('c d h', positive=True)
ident("IMO61 decomposition", ((dd - cs/2)**2 + hh**2) + ((dd + cs/2)**2 + hh**2) + cs**2 - (2*dd**2 + 2*hh**2 + sp.Rational(3, 2)*cs**2))
ident("IMO61 AM-GM step", 2*hh**2 + sp.Rational(3, 2)*cs**2 - 2*sp.sqrt(3)*hh*cs - 2*(hh - sp.sqrt(3)*cs/2)**2)
cot = lambda t: 1/np.tan(t)
zero("sum cot = sum a^2/(4Delta)", cot(A)+cot(B)+cot(C) - (a*a+b*b+c*c)/(4*D), 1 + (a*a+b*b+c*c)/D)
chk("sum cot >= sqrt3", lambda v: v, np.column_stack([cot(A)+cot(B)+cot(C) - sq3]))
chk("Weitzenbock", lambda v: v, np.column_stack([(a*a+b*b+c*c - 4*sq3*D)/(s*s)]))
chk("E Delta <= sqrt3/4 (abc)^(2/3)", lambda v: v, np.column_stack([(sq3/4*(a*b*c)**(2/3) - D)/(s*s)]))
chk("(abc)^(2/3) bound beats Weitzenbock", lambda v: v, np.column_stack([(a*a+b*b+c*c - 3*(a*b*c)**(2/3))/(s*s)]))
t = rng.uniform(1e-4, math.pi/2 - 1e-4, N3)   # right triangle with legs cos t, sin t, hyp 1
rr = (np.cos(t) + np.sin(t) - 1)/2
chk("E right: R >= (1+sqrt2) r", lambda v: v, np.column_stack([0.5 - (1 + math.sqrt(2))*rr]))
close("E right: equality isosceles", 0.5/((2*math.cos(math.pi/4) - 1)/2), 1 + math.sqrt(2))
chk("E sum 1/a >= sqrt3/R", lambda v: v, np.column_stack([(1/a+1/b+1/c)*R - sq3]))
chk("s <= 3sqrt3 R/2", lambda v: v, np.column_stack([1.5*sq3 - s/R]))
chk("Euler R>=2r", lambda v: v, np.column_stack([R/r - 2]))

# revision pass: Weitzenbock proof in Ravi variables
xs, ys_, zs = sp.symbols('x y z', positive=True)
ar_, br_, cr_ = ys_+zs, zs+xs, xs+ys_
ident("Ravi: 2 sum ab - sum a^2 = 4(xy+yz+zx)", 2*(ar_*br_+br_*cr_+cr_*ar_) - (ar_**2+br_**2+cr_**2) - 4*(xs*ys_+ys_*zs+zs*xs))
ident("Ravi: sum a^2 - sum (a-b)^2 = 2 sum ab - sum a^2", (ar_**2+br_**2+cr_**2) - ((ar_-br_)**2+(br_-cr_)**2+(cr_-ar_)**2) - (2*(ar_*br_+br_*cr_+cr_*ar_) - (ar_**2+br_**2+cr_**2)))
chk("(xy+yz+zx)^2 >= 3xyz(x+y+z)", lambda u, v, w: (u*v+v*w+w*u)**2 - 3*u*v*w*(u+v+w), pos3())

# ---------------------------------------------------------------- Section: Leibniz, medians, bisectors
Pt = np.column_stack([rng.uniform(-3, 3, len(a)) * s, rng.uniform(-3, 3, len(a)) * s])   # arbitrary points
dA, dB, dC = nrm(Pt-VA), nrm(Pt-VB), nrm(Pt-VC)
zero("Leibniz", dA**2+dB**2+dC**2 - 3*nrm(Pt-G)**2 - (a*a+b*b+c*c)/3, s*s*10)
zero("sum GA^2 = sum a^2/3", nrm(G-VA)**2+nrm(G-VB)**2+nrm(G-VC)**2 - (a*a+b*b+c*c)/3, s*s)
lam = rng.dirichlet([1, 1, 1], len(a)); X = lam[:, [0]]*VA + lam[:, [1]]*VB + lam[:, [2]]*VC
l1, l2, l3 = lam.T
zero("Lagrange: sum l|PA_i|^2 = |PX|^2 + sum l|XA_i|^2",
     l1*dA**2 + l2*dB**2 + l3*dC**2 - nrm(Pt-X)**2 - (l1*nrm(X-VA)**2 + l2*nrm(X-VB)**2 + l3*nrm(X-VC)**2), s*s*10)
zero("Lagrange: sum l|XA_i|^2 = sum l_i l_j a_ij^2",
     l1*nrm(X-VA)**2 + l2*nrm(X-VB)**2 + l3*nrm(X-VC)**2 - (l1*l2*c*c + l2*l3*a*a + l3*l1*b*b), s*s)
zero("OI^2 via Lagrange", nrm(O-I)**2 - (R*R - a*b*c/(2*s)), R*R)
chk("Ex sum PA^2 >= sum a^2/3", lambda v: v, np.column_stack([(dA**2+dB**2+dC**2 - (a*a+b*b+c*c)/3)/(s*s)]))
chk("Ex sum a^2/3 >= 4 Delta/sqrt3", lambda v: v, np.column_stack([((a*a+b*b+c*c)/3 - 4*D/sq3)/(s*s)]))
ma = np.sqrt(2*b*b+2*c*c-a*a)/2; mb = np.sqrt(2*c*c+2*a*a-b*b)/2; mc = np.sqrt(2*a*a+2*b*b-c*c)/2
wa = 2*b*c*np.cos(A/2)/(b+c); wb = 2*c*a*np.cos(B/2)/(c+a); wc = 2*a*b*np.cos(C/2)/(a+b)
ha, hb, hc = 2*D/a, 2*D/b, 2*D/c
# bisector length from coordinates: foot of bisector divides BC in ratio c:b
Wf = (b[:, None]*VB + c[:, None]*VC)/(b+c)[:, None]
zero("w_a formula (coords)", nrm(Wf-VA) - wa, s)
zero("w_a = 2sqrt(bc)/(b+c) sqrt(s(s-a))", wa - 2*np.sqrt(b*c)/(b+c)*np.sqrt(s*x), s)
chk("h_a <= w_a", lambda v: v, np.column_stack([(wa - ha)/s]))
chk("w_a <= sqrt(s(s-a))", lambda v: v, np.column_stack([(np.sqrt(s*x) - wa)/s]))
chk("sqrt(s(s-a)) <= m_a", lambda v: v, np.column_stack([(ma - np.sqrt(s*x))/s]))
chk("sum w <= sqrt3 s", lambda v: v, np.column_stack([sq3 - (wa+wb+wc)/s]))
chk("sum h <= sqrt3 s", lambda v: v, np.column_stack([sq3 - (ha+hb+hc)/s]))
chk("m_a >= (b^2+c^2)/4R", lambda v: v, np.column_stack([(ma - (b*b+c*c)/(4*R))/s]))
# median extended meets circumcircle at K with AK = (b^2+c^2)/(2 m_a)
Kp = VA + (M - VA) * ((b*b+c*c)/(2*ma) / ma)[:, None]
zero("K on circumcircle", nrm(Kp - O) - R, R)
ar, br, cr = 1.0, np.cos(t), np.sin(t)
zero("m_a = (b^2+c^2)/4R at right angle A", np.sqrt(2*br**2+2*cr**2-ar**2)/2 - (br**2+cr**2)/(4*0.5), 1)
chk("sum m <= 9R/2", lambda v: v, np.column_stack([4.5 - (ma+mb+mc)/R]))
zero("sum m^2 = 3/4 sum a^2", ma**2+mb**2+mc**2 - 0.75*(a*a+b*b+c*c), s*s)
chk("prod m >= r s^2", lambda v: v, np.column_stack([(ma*mb*mc - r*s*s)/s**3]))
chk("prod w <= r s^2", lambda v: v, np.column_stack([(r*s*s - wa*wb*wc)/s**3]))
chk("sum m > 3s/2", lambda v: v, np.column_stack([(ma+mb+mc - 1.5*s)/s]))
chk("sum m < 2s", lambda v: v, np.column_stack([(2*s - (ma+mb+mc))/s]))
chk("sum w^2 <= s^2", lambda v: v, np.column_stack([(s*s - wa*wa - wb*wb - wc*wc)/(s*s)]))
chk("sum a PA^2 >= abc", lambda v: v, np.column_stack([(a*dA**2 + b*dB**2 + c*dC**2 - a*b*c)/s**3]))
zero("sum a IA^2 = abc", a*nrm(I-VA)**2 + b*nrm(I-VB)**2 + c*nrm(I-VC)**2 - a*b*c, s**3)
chk("sum h >= 9r", lambda v: v, np.column_stack([(ha+hb+hc)/r - 9]))

# ---------------------------------------------------------------- Section: R, r, s method
zero("IG^2 = (s^2+5r^2-16Rr)/9", nrm(I-G)**2 - (s*s + 5*r*r - 16*R*r)/9, R*R)
zero("IH^2 = 4R^2+4Rr+3r^2-s^2", nrm(I-H)**2 - (4*R*R + 4*R*r + 3*r*r - s*s), R*R)
chk("Gerretsen lower", lambda v: v, np.column_stack([(s*s - 16*R*r + 5*r*r)/(R*R)]))
chk("Gerretsen upper", lambda v: v, np.column_stack([(4*R*R + 4*R*r + 3*r*r - s*s)/(R*R)]))
rt = np.sqrt(np.maximum(R*(R - 2*r), 0))
chk("Blundon lower", lambda v: v, np.column_stack([(s*s - (2*R*R + 10*R*r - r*r - 2*(R - 2*r)*rt))/(R*R)]), tol=1e-7)
chk("Blundon upper", lambda v: v, np.column_stack([((2*R*R + 10*R*r - r*r + 2*(R - 2*r)*rt) - s*s)/(R*R)]), tol=1e-7)
chk("Blundon lower >= Gerretsen lower", lambda v: v, np.column_stack([((2*R*R + 10*R*r - r*r - 2*(R - 2*r)*rt) - (16*R*r - 5*r*r))/(R*R)]))
chk("Blundon upper <= Gerretsen upper", lambda v: v, np.column_stack([((4*R*R + 4*R*r + 3*r*r) - (2*R*R + 10*R*r - r*r + 2*(R - 2*r)*rt))/(R*R)]))
Rs, rs_ = sp.symbols('R r', positive=True)
ident("Gerretsen-Blundon gap lower", (2*Rs**2 + 10*Rs*rs_ - rs_**2) - (16*Rs*rs_ - 5*rs_**2) - 2*(Rs - 2*rs_)*(Rs - rs_))
ident("Gerretsen-Blundon gap upper", (4*Rs**2 + 4*Rs*rs_ + 3*rs_**2) - (2*Rs**2 + 10*Rs*rs_ - rs_**2) - 2*(Rs - 2*rs_)*(Rs - rs_))
ident("(R-r)^2 - R(R-2r) = r^2", (Rs - rs_)**2 - Rs*(Rs - 2*rs_) - rs_**2)
# isosceles triangles lie on the Blundon boundary
tt = np.linspace(0.05, 1.95, 400)          # isosceles a, 1, 1 with a = tt
Ti = np.column_stack([tt, np.ones_like(tt), np.ones_like(tt)]); di = tri_data(Ti)
Ri, ri, si = di['R'], di['r'], di['s']; rti = np.sqrt(np.maximum(Ri*(Ri - 2*ri), 0))
bl = 2*Ri*Ri + 10*Ri*ri - ri*ri
true("isosceles on Blundon boundary", np.all(np.minimum(np.abs(si*si - bl + 2*(Ri-2*ri)*rti), np.abs(si*si - bl - 2*(Ri-2*ri)*rti)) < 1e-9 * Ri*Ri), "")
chk("ab+bc+ca >= 18Rr", lambda v: v, np.column_stack([(a*b+b*c+c*a - 18*R*r)/(s*s)]))
chk("sum a^2 <= 8R^2+4r^2", lambda v: v, np.column_stack([(8*R*R + 4*r*r - a*a - b*b - c*c)/(R*R)]))
chk("8R^2+4r^2 <= 9R^2", lambda v: v, np.column_stack([(R*R - 4*r*r)/(R*R)]))
zero("sum a^2(b+c-a) = 8sr^2 + 8Rrs", a*a*(b+c-a) + b*b*(c+a-b) + c*c*(a+b-c) - 8*s*r*r - 8*R*r*s, s**3)
chk("IMO 1964", lambda u, v, w: 3*u*v*w - (u*u*(v+w-u) + v*v*(w+u-v) + w*w*(u+v-w)), pos3())
zero("sum tan(A/2) = (4R+r)/s", np.tan(A/2)+np.tan(B/2)+np.tan(C/2) - (4*R + r)/s, (4*R + r)/s)
chk("sum tan(A/2) >= sqrt3", lambda v: v, np.column_stack([np.tan(A/2)+np.tan(B/2)+np.tan(C/2) - sq3]))
chk("(4R+r)^2 >= 3 s^2", lambda v: v, np.column_stack([((4*R + r)**2 - 3*s*s)/(R*R)]))
chk("s^2 >= 27Rr/2", lambda v: v, np.column_stack([(s*s - 13.5*R*r)/(R*R)]))
zero("prod cos = (s^2-(2R+r)^2)/4R^2", np.cos(A)*np.cos(B)*np.cos(C) - (s*s - (2*R + r)**2)/(4*R*R), 1)
acute = (A < math.pi/2) & (B < math.pi/2) & (C < math.pi/2)
true("acute iff s > 2R + r", np.all(acute[np.abs(s - 2*R - r) > 1e-9*R] == (s > 2*R + r)[np.abs(s - 2*R - r) > 1e-9*R]), "")
chk("sum 1/a^2 >= 1/(2Rr)", lambda v: v, np.column_stack([(1/a**2 + 1/b**2 + 1/c**2 - 1/(2*R*r))*R*r]))
chk("1/(2Rr) >= 1/R^2", lambda v: v, np.column_stack([R/(2*r) - 1]))
chk("sum sin^2 <= 9/4", lambda v: v, np.column_stack([2.25 - np.sin(A)**2 - np.sin(B)**2 - np.sin(C)**2]))
chk("sum sin^2 = sum a^2/4R^2 <= 2 + r^2/R^2", lambda v: v, np.column_stack([2 + r*r/(R*R) - (a*a+b*b+c*c)/(4*R*R)]))
chk("s^2 >= 3r(4R+r)", lambda v: v, np.column_stack([(s*s - 3*r*(4*R + r))/(R*R)]))
chk("Gerretsen lower >= 3r(4R+r)", lambda v: v, np.column_stack([(16*R*r - 5*r*r - 3*r*(4*R + r))/(R*R)]))

# ---------------------------------------------------------------- Section: two triangles
uu, vv, ww = sp.symbols('u v w')
ident("[DEF]/Delta = uvw + (1-u)(1-v)(1-w)", 1 - (uu+vv+ww) + (uu*vv+vv*ww+ww*uu) - (uu*vv*ww + (1-uu)*(1-vv)*(1-ww)))
U3 = rng.uniform(0, 1, (N3, 3))
def corner_check(u, v, w):
    return (1 - (u+v+w) + (u*v+v*w+w*u))**2 - 4*(w*(1-v))*(u*(1-w))*(v*(1-u))
chk("[DEF]^2 Delta >= 4 prod corners", corner_check, U3)
# numeric area check of the corner formula on actual triangles
uA, vA, wA = U3[:len(a)].T
Dp = VB + uA[:, None]*(VC-VB); Ep = VC + vA[:, None]*(VA-VC); Fp = VA + wA[:, None]*(VB-VA)
zero("[DEF] formula (coords)", area2(Dp, Ep, Fp)/D - (1 - (uA+vA+wA) + (uA*vA+vA*wA+wA*uA)), 1)
zero("[AFE] formula (coords)", area2(VA, Fp, Ep)/D - wA*(1-vA), 1)
V3 = rng.uniform(0, 1, (N3, 2)); W3 = 1.5 - V3.sum(1); m3 = (W3 > 0) & (W3 < 1)
X3 = np.column_stack([V3[m3], W3[m3]])
chk("u+v+w=3/2 => [DEF] <= 1/4", lambda u, v, w: 0.25 - (1 - (u+v+w) + (u*v+v*w+w*u)), X3)
# pedal triangle: P inside triangle
lamP = rng.dirichlet([1, 1, 1], len(a)); Pin = lamP[:, [0]]*VA + lamP[:, [1]]*VB + lamP[:, [2]]*VC
Pd, Pe, Pf = foot(Pin, VB, VC), foot(Pin, VC, VA), foot(Pin, VA, VB)
zero("pedal area = (R^2-OP^2)/4R^2 Delta (P inside)", area2(Pd, Pe, Pf) - (R*R - nrm(Pin-O)**2)/(4*R*R)*D, D)
Pany = O + (rng.uniform(-2, 2, (len(a), 2)) * R[:, None])
zero("pedal area = |R^2-OP^2|/4R^2 Delta (any P)", area2(foot(Pany, VB, VC), foot(Pany, VC, VA), foot(Pany, VA, VB))
     - np.abs(R*R - nrm(Pany-O)**2)/(4*R*R)*D, D*(1 + nrm(Pany-O)**2/R**2))
zero("pedal side EF = PA sin A", nrm(Pe - Pf) - nrm(Pin - VA)*np.sin(A), s)
zero("contact triangle area = r Delta/2R", area2(foot(I, VB, VC), foot(I, VC, VA), foot(I, VA, VB)) - r*D/(2*R), D)
chk("contact area <= Delta/4", lambda v: v, np.column_stack([0.25 - r/(2*R)]))
zero("pedal(G) area = sum a^2 Delta/36R^2", area2(foot(G, VB, VC), foot(G, VC, VA), foot(G, VA, VB)) - (a*a+b*b+c*c)*D/(36*R*R), D)
chk("pedal(G) area <= Delta/4", lambda v: v, np.column_stack([9*R*R - (a*a+b*b+c*c)]))
zero("orthic area = 2|prod cos| Delta", area2(foot(VA, VB, VC), foot(VB, VC, VA), foot(VC, VA, VB))
     - 2*np.abs(np.cos(A)*np.cos(B)*np.cos(C))*D, D)
zero("R^2 - OH^2 = 8R^2 prod cos", R*R - nrm(O-H)**2 - 8*R*R*np.cos(A)*np.cos(B)*np.cos(C), R*R)
pedper = nrm(Pd-Pe) + nrm(Pe-Pf) + nrm(Pf-Pd)
zero("pedal perimeter = sum a PA / 2R", pedper - (a*nrm(Pin-VA) + b*nrm(Pin-VB) + c*nrm(Pin-VC))/(2*R), s)
chk("pedal perimeter >= 2Delta/R (P inside)", lambda v: v, np.column_stack([(pedper - 2*D/R)/s]))
# Fagnano: acute triangles, random inscribed triangles have perimeter >= orthic = 2Delta/R
ac = acute
Oa, Ob, Oc = foot(VA, VB, VC), foot(VB, VC, VA), foot(VC, VA, VB)
orth = nrm(Oa-Ob) + nrm(Ob-Oc) + nrm(Oc-Oa)
zero("orthic perimeter = 2Delta/R (acute)", (orth - 2*D/R)[ac], s[ac])
zero("orthic perimeter = sum a cos A (acute)", (orth - (a*np.cos(A)+b*np.cos(B)+c*np.cos(C)))[ac], s[ac])
insc = nrm(Dp-Ep) + nrm(Ep-Fp) + nrm(Fp-Dp)
chk("Fagnano: inscribed perimeter >= orthic (acute)", lambda v: v, np.column_stack([((insc - 2*D/R)/s)[ac]]))
D1 = 2*foot(Dp, VA, VB) - Dp; D2 = 2*foot(Dp, VA, VC) - Dp
zero("D1D2 = 2 AD sin A", nrm(D1-D2) - 2*nrm(Dp-VA)*np.sin(A), s)
chk("orthic perimeter <= s", lambda v: v, np.column_stack([1 - (2*D/R)/s]))

# revision pass: Fagnano proof (orthic sides via similar triangles), E3.35 equality examples
Eo, Fo = foot(VB, VC, VA), foot(VC, VA, VB)
zero("orthic: AE = c cos A, AF = b cos A (acute)", (np.abs(nrm(Eo-VA) - c*np.cos(A)) + np.abs(nrm(Fo-VA) - b*np.cos(A)))[ac], s[ac])
zero("orthic: EF = a cos A (acute)", (nrm(Eo-Fo) - a*np.cos(A))[ac], s[ac])
chk("Fagnano: 2 AD sin A >= 2Delta/R for D on BC", lambda v: v, np.column_stack([(2*nrm(Dp-VA)*np.sin(A) - 2*D/R)/s]))
ident("E3.35 equality: u=1-v, w=1/2", (uu*vv*ww - (1-uu)*(1-vv)*(1-ww)).subs({vv: 1-uu, ww: sp.Rational(1, 2)}))
ident("E3.35 equality: u=v=w=1/2", (uu*vv*ww - (1-uu)*(1-vv)*(1-ww)).subs({uu: sp.Rational(1, 2), vv: sp.Rational(1, 2), ww: sp.Rational(1, 2)}))

# ---------------------------------------------------------------- Section: let P be a point
# revision pass: E-M equality, the reflection of the altitude from A in the bisector is AO
bis = (VB-VA)/c[:, None] + (VC-VA)/b[:, None]; bis /= nrm(bis)[:, None]
Ha = foot(VA, VB, VC) - VA; refl_ = 2*(Ha*bis).sum(1)[:, None]*bis - Ha
zero("isogonal of altitude is AO", refl_[:, 0]*(O-VA)[:, 1] - refl_[:, 1]*(O-VA)[:, 0], nrm(refl_)*nrm(O-VA))
fermat_val = np.sqrt((a*a+b*b+c*c)/2 + 2*sq3*D)
sumP = nrm(Pt-VA) + nrm(Pt-VB) + nrm(Pt-VC)
chk("sum PA >= Fermat value (any P)", lambda v: v, np.column_stack([(sumP - fermat_val)/s]))
sumPin = nrm(Pin-VA) + nrm(Pin-VB) + nrm(Pin-VC)
chk("sum PA >= Fermat value (P inside)", lambda v: v, np.column_stack([(sumPin - fermat_val)/s]))
# Fermat point attains it when all angles < 120 deg: Weiszfeld iteration on a subsample
sel = np.where((A < 2*math.pi/3 - 0.05) & (B < 2*math.pi/3 - 0.05) & (C < 2*math.pi/3 - 0.05))[0][:2000]
Fq = G[sel].copy()
for _ in range(3000):
    wts = [1/np.maximum(nrm(Fq - V[sel]), 1e-15) for V in (VA, VB, VC)]
    Fq = sum(w[:, None]*V[sel] for w, V in zip(wts, (VA, VB, VC))) / sum(wts)[:, None]
fv = nrm(Fq-VA[sel]) + nrm(Fq-VB[sel]) + nrm(Fq-VC[sel])
zero("Fermat minimum = sqrt(sum a^2/2 + 2sqrt3 Delta)", fv - fermat_val[sel], s[sel], tol=1e-6)
ang = lambda P, U, W: np.arccos(np.clip((((U-P)*(W-P)).sum(1))/(nrm(U-P)*nrm(W-P)), -1, 1))
zero("Fermat point sees sides at 120 deg", ang(Fq, VA[sel], VB[sel]) - 2*math.pi/3, 1, tol=1e-5)
chk("(sum PA)^2 >= 4 sqrt3 Delta", lambda v: v, np.column_stack([(sumP**2 - 4*sq3*D)/(s*s)]))
chk("sum PA >= 6r (any P)", lambda v: v, np.column_stack([sumP/r - 6]))
chk("sum PA > s (P inside)", lambda v: v, np.column_stack([(sumPin - s)/s]))
chk("sum PA < 2s (P inside)", lambda v: v, np.column_stack([(2*s - sumPin)/s]))
pa_, pb_, pc_ = nrm(Pin - Pd), nrm(Pin - Pe), nrm(Pin - Pf)
zero("sum a p_a = 2 Delta", a*pa_ + b*pb_ + c*pc_ - 2*D, D)
chk("p_a p_b p_c <= 8 Delta^3/(27abc)", lambda v: v, np.column_stack([(8*D**3/(27*a*b*c) - pa_*pb_*pc_)/s**3]))
zero("pedal at G: equal areas", (a*nrm(G - foot(G, VB, VC)) - b*nrm(G - foot(G, VC, VA))), s*s)
chk("IMO 1981: sum a/p_a >= 2s/r", lambda v: v, np.column_stack([(a/pa_ + b/pb_ + c/pc_)*r/(2*s) - 1]))
zero("IMO 1981: value at I", (a/r + b/r + c/r) - 2*s/r, s/r)
# IMO 1991: AI/AA' = (b+c)/(a+b+c)
Ap = (b[:, None]*VB + c[:, None]*VC)/(b+c)[:, None]
Bp = (c[:, None]*VC + a[:, None]*VA)/(c+a)[:, None]
Cp = (a[:, None]*VA + b[:, None]*VB)/(a+b)[:, None]
zero("AI/AA' = (b+c)/2s", nrm(I-VA)/nrm(Ap-VA) - (b+c)/(2*s), 1)
ratio = nrm(I-VA)*nrm(I-VB)*nrm(I-VC)/(nrm(Ap-VA)*nrm(Bp-VB)*nrm(Cp-VC))
chk("IMO 1991 upper 8/27", lambda v: v, np.column_stack([8/27 - ratio]))
chk("IMO 1991 lower 1/4 (strict)", lambda v: v, np.column_stack([ratio - 0.25]), tol=0)
true("IMO 1991 lower is sharp (inf near 1/4)", ratio.min() < 0.2501, f"min {ratio.min():.6f}")
zero("AI BI CI = 4Rr^2", nrm(I-VA)*nrm(I-VB)*nrm(I-VC) - 4*R*r*r, R**3)
chk("4Rr^2 >= 8r^3", lambda v: v, np.column_stack([R/r - 2]))
# Viviani and sqrt3 bound in equilateral triangle of side 1
E1, E2, E3 = np.zeros((N3, 2)), np.tile([1.0, 0.0], (N3, 1)), np.tile([0.5, sq3/2], (N3, 1))
le = rng.dirichlet([1, 1, 1], N3); Pe_ = le[:, [0]]*E1 + le[:, [1]]*E2 + le[:, [2]]*E3
viv = nrm(Pe_ - foot(Pe_, E2, E3)) + nrm(Pe_ - foot(Pe_, E3, E1)) + nrm(Pe_ - foot(Pe_, E1, E2))
zero("Viviani", viv - sq3/2, 1)
chk("equilateral: sum PA >= sqrt3", lambda v: v, np.column_stack([nrm(Pe_-E1) + nrm(Pe_-E2) + nrm(Pe_-E3) - sq3]))

# ---------------------------------------------------------------- Section: Ptolemy
Q = rng.standard_normal((N3, 4, 2)); P1, P2, P3, P4 = Q[:, 0], Q[:, 1], Q[:, 2], Q[:, 3]
chk("Ptolemy inequality", lambda v: v, np.column_stack([nrm(P1-P2)*nrm(P3-P4) + nrm(P1-P4)*nrm(P2-P3) - nrm(P1-P3)*nrm(P2-P4)]))
th = np.sort(rng.uniform(0, 2*math.pi, (N3, 4)), axis=1)
cyc_ = [np.column_stack([np.cos(th[:, k]), np.sin(th[:, k])]) for k in range(4)]
zero("Ptolemy equality (cyclic, in order)", nrm(cyc_[0]-cyc_[1])*nrm(cyc_[2]-cyc_[3]) + nrm(cyc_[0]-cyc_[3])*nrm(cyc_[1]-cyc_[2])
     - nrm(cyc_[0]-cyc_[2])*nrm(cyc_[1]-cyc_[3]), 1)
zc = sp.symbols('z1:5')
ident("complex Ptolemy identity", (zc[0]-zc[1])*(zc[2]-zc[3]) + (zc[0]-zc[3])*(zc[1]-zc[2]) - (zc[0]-zc[2])*(zc[1]-zc[3]))
# Pompeiu: equilateral triangle, any P: PA <= PB + PC
Pp = rng.uniform(-3, 3, (N3, 2))
chk("Pompeiu PA <= PB + PC", lambda v: v, np.column_stack([nrm(Pp-E2) + nrm(Pp-E3) - nrm(Pp-E1)]))
phi = rng.uniform(0, 2*math.pi, N3); Oc_ = (E1+E2+E3)/3; Pc = Oc_ + (1/sq3)*np.column_stack([np.cos(phi), np.sin(phi)])
sgn = lambda P, U, W, Z: np.sign((W-U)[:, 0]*(P-U)[:, 1] - (W-U)[:, 1]*(P-U)[:, 0]) * np.sign((W-U)[:, 0]*(Z-U)[:, 1] - (W-U)[:, 1]*(Z-U)[:, 0])
onarc = sgn(Pc, E2, E3, E1) < 0
zero("Pompeiu equality on arc BC", (nrm(Pc-E2) + nrm(Pc-E3) - nrm(Pc-E1))[onarc], 1)
# quadrilateral area <= (ac+bd)/2 (convex quads from 4 points on sorted angles with random radii)
rad = rng.uniform(0.2, 2, (N3, 4))
Qv = [np.column_stack([rad[:, k]*np.cos(th[:, k]), rad[:, k]*np.sin(th[:, k])]) for k in range(4)]
def poly_area(V):
    s_ = 0
    for k in range(len(V)):
        p, q = V[k], V[(k+1) % len(V)]; s_ = s_ + p[:, 0]*q[:, 1] - p[:, 1]*q[:, 0]
    return 0.5*np.abs(s_)
def convex(V):
    sg = []
    for k in range(len(V)):
        p, q, w = V[k], V[(k+1) % len(V)], V[(k+2) % len(V)]
        sg.append(np.sign((q-p)[:, 0]*(w-q)[:, 1] - (q-p)[:, 1]*(w-q)[:, 0]))
    sg = np.array(sg); return np.all(sg == sg[0], axis=0)
cv = convex(Qv)
QA, QB, QC, QD = [V[cv] for V in Qv]
qa, qb, qc, qd = nrm(QA-QB), nrm(QB-QC), nrm(QC-QD), nrm(QD-QA)
K = poly_area([QA, QB, QC, QD])
chk("quad area <= (ac+bd)/2", lambda v: v, np.column_stack([(qa*qc + qb*qd)/2 - K]))
chk("quad area <= ef/2", lambda v: v, np.column_stack([nrm(QA-QC)*nrm(QB-QD)/2 - K]))
# Bretschneider
angB = ang(QB, QA, QC); angD = ang(QD, QC, QA); sq_ = (qa+qb+qc+qd)/2
zero("Bretschneider", K**2 - ((sq_-qa)*(sq_-qb)*(sq_-qc)*(sq_-qd) - qa*qb*qc*qd*np.cos((angB+angD)/2)**2), sq_**4)
chk("quad area <= p^2/16", lambda v: v, np.column_stack([(2*sq_)**2/16 - K]))
cl = [nrm(cyc_[k]-cyc_[(k+1) % 4]) for k in range(4)]; scy = sum(cl)/2
zero("Brahmagupta (cyclic)", poly_area(cyc_)**2 - (scy-cl[0])*(scy-cl[1])*(scy-cl[2])*(scy-cl[3]), 1)
# square of side 1: sqrt2 PB <= PA + PC, and PA+PB+PC+PD >= 2 sqrt2 inside
SA, SB, SC, SD = [np.tile(v, (N3, 1)) for v in ([0., 0.], [1., 0.], [1., 1.], [0., 1.])]
chk("square: sqrt2 PB <= PA + PC", lambda v: v, np.column_stack([nrm(Pp-SA) + nrm(Pp-SC) - math.sqrt(2)*nrm(Pp-SB)]))
Ps = rng.uniform(0, 1, (N3, 2))
chk("square: sum PA >= 2 sqrt2", lambda v: v, np.column_stack([nrm(Ps-SA)+nrm(Ps-SB)+nrm(Ps-SC)+nrm(Ps-SD) - 2*math.sqrt(2)]))
close("square: centre attains 2 sqrt2", 4*math.sqrt(0.5), 2*math.sqrt(2))
close("pentagon diagonal/side = golden ratio", (2*math.sin(2*math.pi/5))/(2*math.sin(math.pi/5)), (1 + math.sqrt(5))/2)
ident("golden: d^2 = s^2 + s d", ((1 + sp.sqrt(5))/2)**2 - 1 - (1 + sp.sqrt(5))/2)
chk("a PA <= b PB + c PC", lambda v: v, np.column_stack([(b*dB + c*dC - a*dA)/s**2]))
# hexagon problem: AB=BC, CD=DE, EF=FA
HA, HC, HE = [rng.standard_normal((N3, 2)) for _ in range(3)]
def apex(U, W):
    m = (U+W)/2; p = np.column_stack([-(W-U)[:, 1], (W-U)[:, 0]]); return m + rng.uniform(-2, 2, (N3, 1))*p
HB, HD, HF = apex(HA, HC), apex(HC, HE), apex(HE, HA)
hexv = nrm(HB-HC)/nrm(HB-HE) + nrm(HD-HE)/nrm(HD-HA) + nrm(HF-HA)/nrm(HF-HC)
chk("hexagon >= 3/2", lambda v: v, np.column_stack([hexv - 1.5]))
regh = [np.array([[math.cos(k*math.pi/3), math.sin(k*math.pi/3)]]) for k in range(6)]
close("hexagon: regular gives 3/2", 3*nrm(regh[1]-regh[2])[0]/nrm(regh[1]-regh[4])[0], 1.5)

# ---------------------------------------------------------------- Section: isoperimetric theme
chk("Delta <= s^2/(3 sqrt3)", lambda v: v, np.column_stack([(s*s/(3*sq3) - D)/(s*s)]))
chk("given base a and s: Delta <= isosceles", lambda v: v, np.column_stack([(np.sqrt(s*x)*(a/2) - D)/(s*s)]))
chk("Delta <= 3sqrt3 R^2/4", lambda v: v, np.column_stack([(3*sq3/4*R*R - D)/(R*R)]))
chk("Delta <= bc/2", lambda v: v, np.column_stack([(b*c/2 - D)/(s*s)]))
chk("Delta >= 3sqrt3 r^2", lambda v: v, np.column_stack([D/(r*r) - 3*sq3]))
chk("perimeter >= 6 sqrt3 r", lambda v: v, np.column_stack([2*s/r - 6*sq3]))
true("n tan(pi/n) > pi (n=3..10000)", all(n*math.tan(math.pi/n) > math.pi for n in range(3, 10001)), "")
close("regular n-gon area L^2/(4n tan(pi/n)) (n=6, side 1)", 6*1/(4*math.tan(math.pi/6)), 3*sq3/2)
ys = rng.uniform(0, 1, N3)
chk("rectangle in triangle <= Delta/2", lambda v: v, np.column_stack([0.25 - ys*(1 - ys)]))  # a=h=1: area y(1-y), Delta/2=1/4

# ---------------------------------------------------------------- Section: beyond the triangle
P5 = rng.uniform(0, 1, (20000, 5, 2))
dmin = np.min([np.linalg.norm(P5[:, i]-P5[:, j], axis=1) for i in range(5) for j in range(i+1, 5)], axis=0)
true("5 points in unit square: some distance <= sqrt2/2", np.all(dmin <= math.sqrt(0.5) + 1e-12), f"max min {dmin.max():.4f}")
cfg = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]])
close("corners + centre attain sqrt2/2", min(np.linalg.norm(cfg[i]-cfg[j]) for i in range(5) for j in range(i+1, 5)), math.sqrt(0.5))
P10 = rng.uniform(0, 3, (20000, 10, 2))
dmin10 = np.min([np.linalg.norm(P10[:, i]-P10[:, j], axis=1) for i in range(10) for j in range(i+1, 10)], axis=0)
true("10 points in 3x3 square: some distance <= sqrt2", np.all(dmin10 <= math.sqrt(2) + 1e-12), f"max {dmin10.max():.4f}")
e_, f_ = nrm(QA-QC), nrm(QB-QD); per = qa+qb+qc+qd
chk("quad: e+f > p/2", lambda v: v, np.column_stack([e_ + f_ - per/2]), tol=0)
chk("quad: e+f < p", lambda v: v, np.column_stack([per - e_ - f_]), tol=0)
lq = rng.dirichlet([1, 1, 1, 1], len(QA)); Pq = lq[:, [0]]*QA + lq[:, [1]]*QB + lq[:, [2]]*QC + lq[:, [3]]*QD
chk("P in convex quad: sum PA >= e + f", lambda v: v, np.column_stack([nrm(Pq-QA)+nrm(Pq-QB)+nrm(Pq-QC)+nrm(Pq-QD) - e_ - f_]))
th5 = np.sort(rng.uniform(0, 2*math.pi, (N3, 5)), axis=1); rad5 = rng.uniform(0.3, 2, (N3, 5))
V5 = [np.column_stack([rad5[:, k]*np.cos(th5[:, k]), rad5[:, k]*np.sin(th5[:, k])]) for k in range(5)]
c5 = convex(V5); V5 = [V[c5] for V in V5]
per5 = sum(nrm(V5[k]-V5[(k+1) % 5]) for k in range(5)); dia5 = sum(nrm(V5[k]-V5[(k+2) % 5]) for k in range(5))
chk("pentagon: diagonals > perimeter", lambda v: v, np.column_stack([dia5 - per5]), tol=0)
chk("pentagon: diagonals < 2 perimeter", lambda v: v, np.column_stack([2*per5 - dia5]), tol=0)
T3 = rng.uniform(0, 1, (N3, 3, 2))
chk("triangle in unit square: area <= 1/2", lambda v: v, np.column_stack([0.5 - area2(T3[:, 0], T3[:, 1], T3[:, 2])]))
chk("triangle in unit square: perimeter <= 4", lambda v: v, np.column_stack([4 - nrm(T3[:, 0]-T3[:, 1]) - nrm(T3[:, 1]-T3[:, 2]) - nrm(T3[:, 2]-T3[:, 0])]))

# ---------------------------------------------------------------- second revision pass
def angv(P, Q, S):  # angle at Q, vectorised
    u, v = P - Q, S - Q
    return np.arccos(np.clip((u*v).sum(1) / (nrm(u)*nrm(v)), -1, 1))
# E3.7 (Ravi route): 1/(y+z) <= sqrt x/(2 sqrt(xyz)), and sum sqrt x <= sqrt(3s), giving sum 1/a <= sqrt3/(2r)
chk("E3.7: 1/a <= sqrt x / (2 sqrt xyz)", lambda v: v, np.column_stack([(np.sqrt(x)/(2*np.sqrt(x*y*z)) - 1/a)*r]))
chk("E3.7: sum sqrt x <= sqrt(3s)", lambda v: v, np.column_stack([(np.sqrt(3*s) - np.sqrt(x) - np.sqrt(y) - np.sqrt(z))/np.sqrt(s)]))
chk("E3.7: sum 1/a <= sqrt3/(2r)", lambda v: v, np.column_stack([(sq3/(2*r) - 1/a - 1/b - 1/c)*r]))
zero("1/r = sqrt(s/xyz)", 1/r - np.sqrt(s/(x*y*z)), 1/r)
# pedal formula proof, P inside any triangle: angle EDP = angle ACP, PDF = ABP, EDF = their sum;
# the inscribed angle ECP is the supplement of ACP exactly when E falls beyond C
dEDP, dACP = angv(Pe, Pd, Pin), angv(VA, VC, Pin)
zero("pedal: angle EDP = angle ACP (P inside)", dEDP - dACP, 1)
zero("pedal: angle PDF = angle ABP (P inside)", angv(Pin, Pd, Pf) - angv(VA, VB, Pin), 1)
zero("pedal: angle EDF = ACP + ABP (P inside)", angv(Pe, Pd, Pf) - dACP - angv(VA, VB, Pin), 1)
tE = ((Pe - VC)*(VA - VC)).sum(1) / (b*b); beyond = tE < 0
true("pedal: E beyond C needs C obtuse", np.all(C[beyond] > math.pi/2), f"{beyond.sum()} cases")
zero("pedal: E beyond C => ECP = 180 - ACP", (angv(Pe, VC, Pin) - (math.pi - dACP))[beyond], 1)
zero("pedal: E on segment side => ECP = ACP", (angv(Pe, VC, Pin) - dACP)[~beyond], 1)
# Fagnano: sum a cos A = R sum sin 2A = 4R prod sin = 2Delta/R; the bound started from E on CA
zero("sum a cos A = 4R prod sin A = 2Delta/R", a*np.cos(A)+b*np.cos(B)+c*np.cos(C) - 2*D/R, s)
zero("Delta = 2R^2 prod sin A", D - 2*R*R*np.sin(A)*np.sin(B)*np.sin(C), D)
E1 = 2*foot(Ep, VB, VA) - Ep; E2 = 2*foot(Ep, VB, VC) - Ep
zero("E1E2 = 2 BE sin B", nrm(E1-E2) - 2*nrm(Ep-VB)*np.sin(B), s)
zero("2 h_b sin B = 2Delta/R", 2*(2*D/b)*np.sin(B) - 2*D/R, s)
chk("inscribed perimeter >= E1E2 (any triangle)", lambda v: v, np.column_stack([(insc - nrm(E1-E2))/s]))
# E3.49: rectangle with base on BC; feet of the upper vertices lie on BC iff B, C not obtuse
yy = rng.uniform(0, 1, len(a)); hA = 2*D/a
Ptop1 = VA + (1-yy)[:, None]*(VB-VA); Ptop2 = VA + (1-yy)[:, None]*(VC-VA)   # height yy*hA above BC
f1, f2 = foot(Ptop1, VB, VC), foot(Ptop2, VB, VC)
t1 = ((f1-VB)*(VC-VB)).sum(1)/(a*a); t2 = ((f2-VB)*(VC-VB)).sum(1)/(a*a)
nonobt = (B <= math.pi/2) & (C <= math.pi/2)
true("E3.49: feet on BC when B, C not obtuse", np.all(((t1 >= -1e-12) & (t2 <= 1+1e-12))[nonobt]), "")
true("E3.49: a foot leaves BC when B or C obtuse", np.all(((t1 < 0) | (t2 > 1))[~nonobt]), f"{(~nonobt).sum()} obtuse")
rect = nrm(Ptop1-Ptop2) * nrm(Ptop1-f1)
zero("E3.49: area = (a/h) y(h-y)", rect - (a/hA)*(yy*hA)*(hA - yy*hA), D)
chk("E3.49: area <= Delta/2", lambda v: v, np.column_stack([(D/2 - rect)/D]))

finish()
