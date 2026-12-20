from sympy import *
a,b,c,x,y,z=symbols('a b c x y z',positive=True)
# IMO 1983 Ravi
E=a**2*b*(a-b)+b**2*c*(b-c)+c**2*a*(c-a)
R=expand(E.subs({a:y+z,b:z+x,c:x+y},simultaneous=True))
print("IMO83 Ravi:",factor(R))
for t in [x*y**3+y*z**3+z*x**3-x*y*z*(x+y+z), x**3*y+y**3*z+z**3*x-x*y*z*(x+y+z)]:
    print("  ratio", simplify(R/t))
# Nesbitt SOS
N=a/(b+c)+b/(c+a)+c/(a+b)-Rational(3,2)
S=(a-b)**2/(2*(a+c)*(b+c))+(b-c)**2/(2*(b+a)*(c+a))+(c-a)**2/(2*(c+b)*(a+b))
print("Nesbitt SOS:",simplify(N-S))
# Schur pqr
p,q,r=a+b+c,a*b+b*c+c*a,a*b*c
sch1=a*(a-b)*(a-c)+b*(b-a)*(b-c)+c*(c-a)*(c-b)
print("Schur1 pqr:",expand(sch1-(p**3-4*p*q+9*r)))
sch2=a**2*(a-b)*(a-c)+b**2*(b-a)*(b-c)+c**2*(c-a)*(c-b)
print("Schur2 pqr:",expand(sch2-(p**4-5*p**2*q+4*q**2+6*p*r)))
print("Schur2 check:",expand(2*sch2 - ((a-b)**2*(a+b-c)**2+(b-c)**2*(b+c-a)**2+(c-a)**2*(c+a-b)**2)))
# Stolarsky basis
T=a**2*b+a**2*c+b**2*a+b**2*c+c**2*a+c**2*b-6*a*b*c
G=symbols('g0:3'); 
# random symmetric cubic
import random
for _ in range(3):
    al,be,ga=[Rational(random.randint(-9,9)) for _ in range(3)]
    F=al*(a**3+b**3+c**3)+be*(a**2*b+a**2*c+b**2*a+b**2*c+c**2*a+c**2*b)+ga*a*b*c
    v=lambda u,w,s:F.subs({a:u,b:w,c:s})
    print("basis:",expand(F-(v(1,0,0)*sch1+v(1,1,0)/2*T+v(1,1,1)*a*b*c)))
# a^3+b^3+c^3-3abc
print(factor(a**3+b**3+c**3-3*a*b*c))
print("prod-8abc:",expand((a+b)*(b+c)*(c+a)-8*a*b*c-(c*(a-b)**2+a*(b-c)**2+b*(c-a)**2)))
# tangent line checks
X=symbols('X')
print(factor(1/(1+X**2)-(2-X)/2))
print(factor((4*X+4)/3-(X+3)**2/(3*X**2-6*X+9)))
print(factor((36*X+3)/50-X/(1+X**2)))
print(factor((3-2*X)**2/(2*X**2-6*X+9)-(Rational(1,5)-Rational(18,25)*(X-1))))
t=symbols('t'); print(factor(2*t**2+(3-2*t)**2+t**2*(3-2*t)-4))
# Cyclic 4/27
print(factor(b*(a+c)**2-(a**2*b+b**2*c+c**2*a+a*b*c)))
# Stolarsky example
F=2*(a+b+c)*(a**2+b**2+c**2)-3*(a**3+b**3+c**3+3*a*b*c)
print([F.subs({a:u,b:w,c:s}) for (u,w,s) in [(1,1,1),(1,1,0),(2,1,1),(3,1,1)]])
F2=3*a*b*c-(a**2*(b+c-a)+b**2*(c+a-b)+c**2*(a+b-c))
print([F2.subs({a:u,b:w,c:s}) for (u,w,s) in [(1,1,1),(1,1,0),(2,1,1)]])
