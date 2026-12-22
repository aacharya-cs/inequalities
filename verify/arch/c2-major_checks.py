import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent)); from vlib import *
# Archetypes of the majorisation technique (section c2-major)
def majorises(x, y, tol=1e-9, weak=False):
    """x majorises y (rows); weak: partial sums >= including the total."""
    xs = -np.sort(-x, 1); ys = -np.sort(-y, 1)
    X = np.cumsum(xs, 1); Y = np.cumsum(ys, 1)
    ok = (X[:, :-1] >= Y[:, :-1] - tol).all(1)
    ok &= (X[:, -1] >= Y[:, -1] - tol) if weak else (np.abs(X[:, -1] - Y[:, -1]) <= tol * np.maximum(1, np.abs(X[:, -1])))
    return ok.all()
U = lambda lo, hi, shape: rng.uniform(lo, hi, shape)
x_, s_, u_ = sp.symbols('x s u', real=True)

# T01: x>=y>=z>=0, x<=3, x+y<=5, sum 6
V = -np.sort(-norm_sum(nonneg3(), 6), 1)
V = V[(V[:,0] <= 3) & (V[:,0]+V[:,1] <= 5)]
true("T01 samples exist", len(V) > 1000, f"{len(V)}")
true("T01 (3,2,1) majorises", majorises(np.tile([3,2,1.], (len(V),1)), V))
chk("T01 cubes <= 36", lambda x,y,z: 36 - x**3-y**3-z**3, V)
chk("T01 roots >= ...", lambda x,y,z: np.sqrt(x)+np.sqrt(y)+np.sqrt(z) - (math.sqrt(3)+math.sqrt(2)+1), V)
close("T01 equality", 27+8+1, 36)
W = -np.sort(-norm_sum(nonneg3(), 6), 1); W = W[W[:,0] <= 3]
chk("T01 variation: no second cap, bound 54", lambda x,y,z: 54 - x**3-y**3-z**3, W)
# T02 triangle
Tr = triangles()
chk("T02", lambda a,b,c: 1/(b+c-a)+1/(c+a-b)+1/(a+b-c) - 1/a-1/b-1/c, Tr)
S = -np.sort(-Tr, 1); a, b, c = S.T
true("T02 majorisation", majorises(np.column_stack([a+b-c, a+c-b, b+c-a]), S))
chk("T02 Padoa", lambda a,b,c: a*b*c - (b+c-a)*(c+a-b)*(a+b-c), Tr)
# T03 angles <= 2pi/3
A = triangle_angles(); A = A[(A <= 2*math.pi/3).all(1)]
chk("T03 sum sin > sqrt3", lambda x,y,z: np.sin(x)+np.sin(y)+np.sin(z) - math.sqrt(3), A)
e = 1e-6; close("T03 limit", math.sin(2*math.pi/3)+math.sin(math.pi/3-e)+math.sin(e), math.sqrt(3), 1e-5)
true("T03 majorisation", majorises(np.tile([2*math.pi/3, math.pi/3, 0], (len(A),1)), A))
# T04 Popoviciu
P3 = reals(3, 100000, 5)
fs = {"t^2": lambda t: t*t, "e^t": np.exp, "|t|": np.abs, "t^4": lambda t: t**4, "max(t,0)": lambda t: np.maximum(t, 0)}
for nm, f in fs.items():
    chk(f"T04 Popoviciu {nm}", lambda x,y,z,f=f: f(x)+f(y)+f(z)+3*f((x+y+z)/3) - 2*(f((x+y)/2)+f((y+z)/2)+f((z+x)/2)), P3)
Q3 = np.exp(rng.uniform(-3, 3, (100000, 3)))
chk("T04 Popoviciu 1/t", lambda x,y,z: 1/x+1/y+1/z+9/(x+y+z) - 2*(2/(x+y)+2/(y+z)+2/(z+x)), Q3)
xs = -np.sort(-P3, 1); x, y, z = xs.T; s = (x+y+z)/3
L = np.column_stack([x, y, z, s, s, s]); R = np.column_stack([(x+y)/2, (x+y)/2, (x+z)/2, (x+z)/2, (y+z)/2, (y+z)/2])
true("T04 six-vector majorisation", majorises(L, R))
# T05 box [-1,2], n=10, sum 10
cv = np.array([2]*6 + [1] + [-1]*3, float)
close("T05 corner sum", cv.sum(), 10); close("T05 max 28", (cv**2).sum(), 28)
Bx = U(-1, 2, (300000, 10))
# project onto sum 10 by a feasible shift-and-clip iteration
for _ in range(60):
    Bx = np.clip(Bx + (10 - Bx.sum(1, keepdims=True))/10, -1, 2)
Bx = Bx[np.abs(Bx.sum(1) - 10) < 1e-9]
true("T05 samples", len(Bx) > 1000, f"{len(Bx)}")
true("T05 corner majorises samples", majorises(np.tile(cv, (len(Bx),1)), Bx))
chk("T05 sum squares <= 28", lambda *c: 28 - sum(ci**2 for ci in c), Bx)
close("T05 variation sum 9", (np.array([2]*6+[0]+[-1]*3)**2).sum(), 27)
# T06
B4 = U(0, 1, (300000, 4))
for _ in range(60): B4 = np.clip(B4 + (2.5 - B4.sum(1, keepdims=True))/4, 0, 1)
B4 = B4[np.abs(B4.sum(1)-2.5) < 1e-9]
chk("T06 sum cubes <= 17/8", lambda *c: 17/8 - sum(ci**3 for ci in c), B4)
close("T06 equality", 1+1+1/8, 17/8)
# T07
B3 = U(1, 3, (300000, 3))
for _ in range(60): B3 = np.clip(B3 + (6 - B3.sum(1, keepdims=True))/3, 1, 3)
B3 = B3[np.abs(B3.sum(1)-6) < 1e-9]
chk("T07 abc >= 6", lambda a,b,c: a*b*c - 6, B3); chk("T07 abc <= 8", lambda a,b,c: 8 - a*b*c, B3)
# T08 weak
y4 = np.array([4,3,2,1.])
G = -np.sort(-np.exp(rng.uniform(-1, 2.5, (400000, 4))), 1); Gc = np.cumsum(G, 1)
G = G[(Gc >= np.cumsum(y4) - 1e-12).all(1)]
true("T08 samples", len(G) > 1000, f"{len(G)}")
chk("T08 sum squares >= 30", lambda *c: sum(ci**2 for ci in c) - 30, G)
xc = np.array([5,3,2,1.]); true("T08 (5,3,2,1) admissible", (np.cumsum(xc) >= np.cumsum(y4)).all())
true("T08 1/t fails", (1/xc).sum() < (1/y4).sum(), f"{(1/xc).sum():.4f} < {(1/y4).sum():.4f}")
# T09
for n in (2, 3, 5):
    yv = np.arange(n, 0, -1.)
    H = -np.sort(-U(0, n, (300000, n)), 1); H = H[(np.cumsum(H, 1) <= np.cumsum(yv) + 1e-12).all(1)]
    chk(f"T09 n={n}", lambda *c, yv=yv: (yv**2).sum() - sum(ci**2 for ci in c), H)
true("T09 sqrt counterexample", 2*math.sqrt(1.5) > 1+math.sqrt(2))
# T10
N3 = nonneg3(); N3 = N3[(N3 < 3).all(1)]
chk("T10 exp", lambda a,b,c: np.exp(a*a)+np.exp(b*b)+np.exp(c*c) - np.exp(a*b)-np.exp(b*c)-np.exp(c*a), N3)
S3 = -np.sort(-N3, 1); a, b, c = S3.T
true("T10 weak majorisation", majorises(np.column_stack([a*a, b*b, c*c]), np.column_stack([a*b, a*c, b*c]), weak=True))
chk("T10 second partial sum", lambda a,b,c: a*a+b*b-a*b-a*c - (a-b)**2, S3)
# T11
ident("T11 line", (3*x_+1)/4 - x_**3 - (1-x_)*(2*x_+1)**2/4)
for n in (3, 4, 5, 6, 7, 9):
    Z = U(-1, 1, (200000, n))
    for _ in range(80): Z = np.clip(Z - Z.mean(1, keepdims=True), -1, 1)
    Z = Z[np.abs(Z.sum(1)) < 1e-9]
    chk(f"T11 n={n} sum cubes <= n/4", lambda *c, n=n: n/4 - sum(ci**3 for ci in c), Z)
close("T11 equality n=6", 2 + 4*(-0.125), 6/4)
# T12 (x in [-1,2], sum 0, sum cubes <= 2n)
ident("T12 factor", 3*x_ + 2 - x_**3 - (x_+1)**2*(2-x_))
for n in (3, 4, 5, 6, 9):
    Z = U(-1, 2, (200000, n))
    for _ in range(80): Z = np.clip(Z - Z.mean(1, keepdims=True), -1, 2)
    Z = Z[np.abs(Z.sum(1)) < 1e-9]
    chk(f"T12 n={n} sum cubes <= 2n", lambda *c, n=n: 2*n - sum(ci**3 for ci in c), Z)
close("T12 equality n=3 sum", 2 - 1 - 1, 0); close("T12 equality n=3 cubes", 8 - 1 - 1, 6)
# T13
Z = U(-1, 1, (1000000, 4))
for _ in range(80): Z = np.clip(Z - Z.mean(1, keepdims=True), -1, 1)
Z = Z[np.abs(Z.sum(1)) < 1e-9]
chk("T13 sum cubes <= 8/9", lambda *c: 8/9 - sum(ci**3 for ci in c), Z)
close("T13 equality", 1 - 3/27, 8/9)
ident("T13 h'", sp.diff(1 + (s_-1)**3 - s_**3/4, s_) - 3*(s_/2-1)*(3*s_/2-1))
close("T13 h(1)", 1 - 1/4, 3/4)
g = np.linspace(-1, 1, 121)  # step 1/60, contains -1/3 and 1
G3 = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); w4 = -G3.sum(1); ok = np.abs(w4) <= 1 + 1e-12
best = ((G3[ok]**3).sum(1) + w4[ok]**3).max()
close("T13 numerical maximum", best, 8/9, 1e-5)
# T14
X = norm_sum(nonneg3(), 1)
chk("T14 lower", lambda a,b,c: np.sqrt(a)+np.sqrt(b)+np.sqrt(c) - 1, X)
chk("T14 upper", lambda a,b,c: math.sqrt(3) - np.sqrt(a)-np.sqrt(b)-np.sqrt(c), X)
# T15
B3 = U(0, 2, (300000, 3))
for _ in range(60): B3 = np.clip(B3 + (3 - B3.sum(1, keepdims=True))/3, 0, 2)
B3 = B3[np.abs(B3.sum(1)-3) < 1e-9]
chk("T15", lambda x,y,z: 17 - x**4-y**4-z**4, B3)
# T16
Aa = triangle_angles(acute=True)
chk("T16 acute cos sum > 1", lambda x,y,z: np.cos(x)+np.cos(y)+np.cos(z) - 1, Aa)
chk("T16 any triangle", lambda x,y,z: np.cos(x)+np.cos(y)+np.cos(z) - 1, triangle_angles())
# T17 decoy
ident("T17 factor", x_**4 + 2*x_ - 2*x_**3 - 1 - (x_-1)**3*(x_+1))
chk("T17 x>=1", lambda t: t**4 + 2*t - 2*t**3 - 1, (1 + np.exp(rng.uniform(-8, 3, 100000)))[:, None])
true("T17 fails at 1/2", 1/16 + 1 < 1/4 + 1)
true("T17 vectors incomparable", 4 >= 3 and 4+1 < 3+3)
# T18
L3 = U(-math.log(2), math.log(2), (300000, 3))
for _ in range(80): L3 = np.clip(L3 - L3.mean(1, keepdims=True), -math.log(2), math.log(2))
L3 = L3[np.abs(L3.sum(1)) < 1e-9]
chk("T18 a+b+c <= 7/2", lambda u,v,w: 3.5 - np.exp(u)-np.exp(v)-np.exp(w), L3)
# T19
B = U(1, 2, (400000, 3)); B[:50000] = np.round(B[:50000])
chk("T19 <= 10", lambda a,b,c: 10 - (a+b+c)*(1/a+1/b+1/c), B)
close("T19 (2,1,1)", 4*(0.5+2), 10); close("T19 (2,2,1)", 5*(1+1), 10)
ident("T19 middle piece", (u_+3)*(sp.Rational(3,2) + 1/u_) - (sp.Rational(11,2) + 3*u_/2 + 3/u_))
ident("T19 F' third piece", sp.diff(s_*(1 + 1/(s_-4)), s_) - (s_-2)*(s_-6)/(s_-4)**2)
ident("T19 F' first piece", sp.diff(s_*(2 + 1/(s_-2)), s_) - (2 - 2/(s_-2)**2))
# Olympiad problems
# O1 IMO Shortlist 1991
for n in [2, 3, 4, 6]:
    Z = rng.dirichlet([0.5]*n, 100000)
    pair = sum(Z[:, i]*Z[:, j]*(Z[:, i]+Z[:, j]) for i in range(n) for j in range(i+1, n))
    true(f"O1 ISL1991 n={n} max<=1/4", pair.max() <= 0.25+1e-12, f"max={pair.max():.6f}")
    close(f"O1 collapse n={n}", np.abs(pair - (Z**2*(1-Z)).sum(1)).max(), 0)
ident("O1 line", x_/4 - (x_**2-x_**3) - x_*(x_-sp.Rational(1,2))**2)
close("O1 attained", 2*(0.25*0.5), 0.25)
close("O1 k equal entries k=2", (2-1)/4, 0.25); true("O1 k=3 smaller", (3-1)/9 < 0.25)
finish()
