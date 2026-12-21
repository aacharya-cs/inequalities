"""Original symbolic identity checks (sympy). Every line prints OK or FAIL; the script exits non-zero on any failure."""
import random, sys
from sympy import *
a,b,c,x,y,z=symbols('a b c x y z',positive=True)
fails=[]
def ident(name,expr):
    good=simplify(expand(expr))==0
    print(("OK  " if good else "FAIL"),name)
    if not good: fails.append(name)
def equal(name,got,want):
    good=got==want
    print(("OK  " if good else "FAIL"),f"{name}: {got}")
    if not good: fails.append(name)

# IMO 1983 in Ravi form: 2(xy^3+yz^3+zx^3-xyz(x+y+z))
E=a**2*b*(a-b)+b**2*c*(b-c)+c**2*a*(c-a)
R=expand(E.subs({a:y+z,b:z+x,c:x+y},simultaneous=True))
ident("IMO 1983 Ravi form",R-2*(x*y**3+y*z**3+z*x**3-x*y*z*(x+y+z)))
# Nesbitt SOS
N=a/(b+c)+b/(c+a)+c/(a+b)-Rational(3,2)
S=(a-b)**2/(2*(a+c)*(b+c))+(b-c)**2/(2*(b+a)*(c+a))+(c-a)**2/(2*(c+b)*(a+b))
ident("Nesbitt SOS",together(N-S))
# Schur in pqr (Appendix A toolkit)
p,q,r=a+b+c,a*b+b*c+c*a,a*b*c
sch1=a*(a-b)*(a-c)+b*(b-a)*(b-c)+c*(c-a)*(c-b)
ident("Schur t=1 pqr: p^3-4pq+9r",sch1-(p**3-4*p*q+9*r))
sch2=a**2*(a-b)*(a-c)+b**2*(b-a)*(b-c)+c**2*(c-a)*(c-b)
ident("Schur t=2 pqr: p^4-5p^2q+4q^2+6pr",sch2-(p**4-5*p**2*q+4*q**2+6*p*r))
ident("Schur t=2 SOS",2*sch2-((a-b)**2*(a+b-c)**2+(b-c)**2*(b+c-a)**2+(c-a)**2*(c+a-b)**2))
# pqr toolkit identities (Appendix A)
ident("pqr sum a^2",a**2+b**2+c**2-(p**2-2*q))
ident("pqr sum a^3",a**3+b**3+c**3-(p**3-3*p*q+3*r))
ident("pqr sum a^2b^2",a**2*b**2+b**2*c**2+c**2*a**2-(q**2-2*p*r))
ident("pqr prod(a+b)",(a+b)*(b+c)*(c+a)-(p*q-r))
ident("pqr sym a^2b",a**2*b+a**2*c+b**2*a+b**2*c+c**2*a+c**2*b-(p*q-3*r))
# Stolarsky basis: every symmetric cubic is F(1,0,0) Schur + F(1,1,0)/2 T + F(1,1,1) abc
T=a**2*b+a**2*c+b**2*a+b**2*c+c**2*a+c**2*b-6*a*b*c
random.seed(1)
for i in range(3):
    al,be,ga=[Rational(random.randint(-9,9)) for _ in range(3)]
    F=al*(a**3+b**3+c**3)+be*(a**2*b+a**2*c+b**2*a+b**2*c+c**2*a+c**2*b)+ga*a*b*c
    v=lambda u,w,s:F.subs({a:u,b:w,c:s})
    ident(f"Stolarsky basis, random cubic {i+1}",F-(v(1,0,0)*sch1+v(1,1,0)/2*T+v(1,1,1)*a*b*c))
ident("a^3+b^3+c^3-3abc factorisation",a**3+b**3+c**3-3*a*b*c-(a+b+c)*(a**2+b**2+c**2-a*b-b*c-c*a))
ident("prod(a+b)-8abc SOS",(a+b)*(b+c)*(c+a)-8*a*b*c-(c*(a-b)**2+a*(b-c)**2+b*(c-a)**2))
# tangent line factorisations
X=symbols('X')
ident("tangent 1/(1+X^2)",1/(1+X**2)-(2-X)/2-X*(X-1)**2/(2*(X**2+1)))
ident("tangent USAMO 2003",(4*X+4)/3-(X+3)**2/(3*X**2-6*X+9)-(X-1)**2*(4*X+3)/(3*(X**2-2*X+3)))
ident("tangent X/(1+X^2) at 1/3",(36*X+3)/50-X/(1+X**2)-(3*X-1)**2*(4*X+3)/(50*(X**2+1)))
ident("tangent Japan 1997",(3-2*X)**2/(2*X**2-6*X+9)-(Rational(1,5)-Rational(18,25)*(X-1))-18*(X-1)**2*(2*X+1)/(25*(2*X**2-6*X+9)))
t=symbols('t')
ident("uvw slice 2t^2+(3-2t)^2+t^2(3-2t)-4",2*t**2+(3-2*t)**2+t**2*(3-2*t)-4+(t-1)**2*(2*t-5))
# cyclic 4/27
ident("cyclic 4/27 step",b*(a+c)**2-(a**2*b+b**2*c+c**2*a+a*b*c)-c*(a-b)*(b-c))
# Stolarsky example and its counterexample outside triangles
F=2*(a+b+c)*(a**2+b**2+c**2)-3*(a**3+b**3+c**3+3*a*b*c)
equal("Stolarsky example at (1,1,1),(1,1,0),(2,1,1),(3,1,1)",[F.subs({a:u,b:w,c:s}) for (u,w,s) in [(1,1,1),(1,1,0),(2,1,1),(3,1,1)]],[0,2,0,-4])
F2=3*a*b*c-(a**2*(b+c-a)+b**2*(c+a-b)+c**2*(a+b-c))
equal("IMO 1964 cubic at (1,1,1),(1,1,0),(2,1,1)",[F2.subs({a:u,b:w,c:s}) for (u,w,s) in [(1,1,1),(1,1,0),(2,1,1)]],[0,0,2])

print(f"\ncheck_ids.py: {len(fails)} failed" + (": "+", ".join(fails) if fails else ""))
sys.exit(1 if fails else 0)
