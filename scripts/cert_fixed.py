"""Validated local fold at fixed J=0.75 from native uPMR witnesses, using integer residual
polynomials. Also encloses the energy and gate derivatives needed for the bandwidth expansion."""
from collections import defaultdict
from pathlib import Path
from itertools import product
import sys, subprocess, math
import numpy as np
from mpmath import iv
iv.dps=28
I=iv.mpf
S=10**10
def slope(v):
    t=step*100
    if v in [0,t,-t,3*t//2,-3*t//2]:return v,0
    for j in (1,2):
        x=math.isqrt(2*(t*10**6)**2)//j
        if abs(abs(v)*10**6-x)<5*10**6:return (x if v>0 else -x),1
    raise AssertionError(v)
center=(163947221, 534805331, -55965455)  # units 1e-8
step=25000
depth=18
def read(u,j):
    path=Path(sys.argv[1])/f'u{u}_{j}.txt'
    c=[(v+step*(j==i))/1e8 for i,v in enumerate(center)]
    args=['./upmr','--scatter','--target','ring','--interaction',u,'--length',48,'--radius',21,
          '--coupling',c[0],'--potential',c[1],'--hop',.75,'--energy',c[2],'--verify-ball',depth,'--witness',path]
    if "--reuse" not in sys.argv: subprocess.run(list(map(str,args)),check=True,stdout=subprocess.DEVNULL)
    with path.open() as f:
        n,k=map(int,next(f).split())
        bare=[list(map(int,next(f).split())) for _ in range(3)]
        rows=[list(map(int,next(f).split())) for _ in range(n)]
        edges={}
        for line in f:
            i,*e=map(int,line.split())
            for y,t in zip(e[::2],e[1::2]):
                assert (i,y) not in edges
                edges[i,y]=t
        return bare,rows,edges
def build(u):
    H,R,E=zip(*(read(u,j) for j in range(-1,3)))
    n=len(R[0])
    assert all(len(r)==n for r in R) and all(e.keys()==E[0].keys() for e in E)
    def affine(t):
        return (t[0],)+tuple(v-t[0] for v in t[1:])
    def coeff(t):
        return (t[0]*10**6,)+tuple(slope(x)[0]*(10**6 if slope(x)[1]==0 else 1) for x in affine(t)[1:])
    # Monomials are sorted tuples of indices. 0 denotes the constant coefficient.
    def key(*seq):return tuple(sorted(i for i in seq if i))
    def blank():return [[defaultdict(int) for _ in range(3)] for _ in range(3)]
    P,pe=blank(),blank()
    for a,b in product(range(3),repeat=2):
        for i,v in enumerate(coeff([h[a][b] for h in H])):
            P[a][b][key(i)]=v*S*S
            pe[a][b][key(i)]=(2*10**6 if i==0 else 1)*S*S
    incoming=[[] for _ in range(n)]
    for edge in E[0]:
        x,y=edge
        incoming[y].append((x,coeff([e[edge] for e in E])))
    X=[[affine(vals) for vals in list(zip(*rows))[4:]] for rows in zip(*R)]
    sq=0
    for y,rows in enumerate(zip(*R)):
        diag,*B=[coeff(vals) for vals in list(zip(*rows))[:4]]
        for b in range(3):
            # r=B-MX in units of 1/(10^6 S^2). The intercept radius
            # is 2/S and the analytically identified slope radius is 1/(10^6 S).
            r=defaultdict(int); err=defaultdict(int)
            for j,v in enumerate(B[b]):
                r[key(j)]+=v*S
                if any(B[b]): err[key(j)]+=(1 if j else 2*10**6)*S
            for x,w in incoming[y]+[(y,tuple(-v for v in diag))]:
                for i,z in enumerate(X[x][b]):
                    if not z:continue
                    for j,v in enumerate(w):
                        t=key(i,j)
                        r[t]+=v*z
                        err[t]+=(1 if j else 2*10**6)*abs(z)
            sq+=(sum(map(abs,r.values()))+sum(err.values()))**2
            for a in range(3):
                for i,z in enumerate(X[y][a]):
                    if not z:continue
                    for t,v in r.items():
                        s=key(i,*t)
                        P[a][b][s]+=z*v
                        pe[a][b][s]+=abs(z)*err[t]
                for i,z in enumerate(X[y][b]):
                    if not z or not any(B[a]):continue
                    for j,v in enumerate(B[a]):
                        s=key(i,j)
                        P[a][b][s]+=v*z*S
                        pe[a][b][s]+=abs(z)*(1 if j else 2*10**6)*S
    poly=[[{t:I([v-pe[a][b][t],v+pe[a][b][t]])/S**3/10**6 for t,v in P[a][b].items()}
           for b in range(3)] for a in range(3)]
    rem=I(10*sq)/S**4/10**12
    print('U',u,'shell',n,'uniform remainder',rem,flush=True)
    return poly,rem

# Second order jets in (g,V,E), fixed J=0.75, with raw, unscaled derivatives.
class Jet:
    def __init__(self,x,g=None,h=None):
        self.x=x
        self.g=g or [I(0)]*3
        self.h=h or [[I(0)]*3 for _ in range(3)]
    def __add__(a,b):
        return Jet(a.x+b.x,[a.g[i]+b.g[i] for i in range(3)],
            [[a.h[i][j]+b.h[i][j] for j in range(3)] for i in range(3)])
    def __sub__(a,b):return a+Jet(I(-1))*b
    def __mul__(a,b):
        return Jet(a.x*b.x,[a.g[i]*b.x+b.g[i]*a.x for i in range(3)],
            [[a.h[i][j]*b.x+b.h[i][j]*a.x+a.g[i]*b.g[j]+a.g[j]*b.g[i]
               for j in range(3)] for i in range(3)])

def evaluate(data,rad):
    h=I(step)/10**8
    r=I(rad)/10**10
    delta=I([-1,1])*r
    x=[Jet(I(c)/10**8+delta,[I(int(i==j)) for i in range(3)]) for j,c in enumerate(center)]
    z=[Jet(delta/h,[I(int(i==j))/h for i in range(3)]) for j in range(3)]
    def enclose(pair):
        poly,rem=pair
        def elt(p):
            ans=Jet(I(0))
            for indices,v in p.items():
                term=Jet(v)
                for j in indices:term=term*z[j-1]
                ans=ans+term
            e=I([-1,1])*rem
            return ans+Jet(e,[e/(h-r)]*3,
               [[(1+int(i==j))*e/(h-r)**2 for i in range(3)] for j in range(3)])
        return [[elt(p) for p in row] for row in poly]
    def cof(a):return a[1][1]*a[2][2]-a[1][2]*a[2][1]
    def det(m):
        a,b,c=m
        return a[0]*cof(m)-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
    weak,strong=map(enclose,data)
    P=det(weak); D=det(strong)
    N=x[1]*D-x[0]*x[0]*cof(strong)
    assert cof(weak).x>0 and D.x>0 and P.g[1]>0
    # tangency condition P_V N_g - P_g N_V = 0
    f=[P.x,N.x,P.g[1]*N.g[0]-P.g[0]*N.g[1]]
    df=[P.g,N.g,[P.h[1][i]*N.g[0]+P.g[1]*N.h[0][i]-P.h[0][i]*N.g[1]-P.g[0]*N.h[1][i] for i in range(3)]]
    v=-P.g[0]/P.g[1]
    def bend(t):return t.h[0][0]+2*v*t.h[0][1]+v*v*t.h[1][1]
    a=(N.g[2]-N.g[1]*P.g[2]/P.g[1])/D.x
    b=(bend(N)-N.g[1]*bend(P)/P.g[1])/(2*D.x)
    speed=iv.sqrt(4-x[2].x*x[2].x)
    C=b*b/(2*speed**2)
    d=-speed*P.g[2]/(x[0].x**2*cof(weak).x)+N.g[2]/(speed*D.x)
    # Taylor coefficients of u=vP/Q_1 and w=Q_2/(vP_2) in the incident energy at
    # fixed g,V, and their gate derivatives, at the exact root P=N=0. Here Q=g^2 C_1,
    # so that u=-vP/(Q-VP), and the speed v=sqrt(4-E^2) varies with E.
    Q=x[0]*x[0]*cof(weak); Qx=Q.x; E=x[2].x; vp=-E/speed
    u1=-speed*P.g[2]/Qx
    w1=N.g[2]/(speed*D.x)
    u2=-vp*P.g[2]/Qx-(speed/2)*(P.h[2][2]/Qx-2*P.g[2]*(Q.g[2]-x[1].x*P.g[2])/Qx**2)
    w2=(N.h[2][2]/D.x-2*N.g[2]*D.g[2]/D.x**2)/(2*speed)+(N.g[2]/D.x)*E/speed**3
    alpha=speed*P.g[1]/Qx
    beta=N.g[1]/(speed*D.x)
    d1=u1+w1; d2=u2+w2
    extra=[('u1',u1),('w1',w1),('u2',u2),('w2',w2),('d2',d2),('alpha',alpha),('beta',beta),
           ('beta-alpha',beta-alpha),('A direct',(u1*u1+w1*w1)/2),('energy resolved d1^2/4',d1*d1/4),
           ('full lower coefficient d1^4/4',d1**4/4),('B joint',(d1**4+d2*d2)/4),
           ('gate shift -d2/(beta-alpha)',-d2/(beta-alpha)),('gate only quadratic',(alpha**2+beta**2)/2),
           ('fixed gate quadratic',(alpha**2+beta**2)*v*v/2),('optimized C',C*alpha**2/(alpha**2+beta**2)),
           ('sqrt(C/A)',iv.sqrt(C/((u1*u1+w1*w1)/2)))]
    assert u1<0 and w1>0 and beta-alpha>0
    return f,df,[v,a,b,C,d],extra
def certify(data):
    f,j,_,_=evaluate(data,0)
    print('equations at center',f,flush=True)
    C=np.linalg.inv([[float(t.mid) for t in row] for row in j])
    C=[[I(str(x)) for x in row] for row in C]
    for rad in [1000,3000,10000,30000,100000,500000,1200000,1900000]:
        _,d,pars,extra=evaluate(data,rad)
        r=I(rad)/10**10
        norms=[]
        for i in range(3):
            q=abs(sum(C[i][k]*f[k] for k in range(3)))/r
            q+=sum(abs(int(i==l)-sum(C[i][k]*d[k][l] for k in range(3))) for l in range(3))
            norms.append(float(q.b))
        print('radius',rad*1e-10,'row bounds',norms)
        if max(norms)<.999 and pars[1]<0 and pars[2]>0 and pars[4]>0:
            for name,y in zip(['Vg','a','b','quartic coefficient','d1'],pars):print(name,y)
            for name,y in extra:print(name,y)
            return rad
    raise AssertionError("box inconclusive")
if __name__=='__main__':
    Path(sys.argv[1]).mkdir(exist_ok=True)
    rad=certify([build(u) for u in (1,6.5)])

