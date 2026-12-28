"""Integer residual and interval checks for the simultaneous reflection/transmission window."""
from pathlib import Path
import subprocess, sys, tempfile
from fractions import Fraction as F
from itertools import product

S=10**10
# Rounding allowance in units of 1/S, including serialization and native row assembly.
err=2
exe=sys.argv[1] if len(sys.argv)>1 else './upmr'

class Interval:
    def __init__(self,a,b=None):
        self.lo=F(a)
        self.hi=F(b) if b is not None else self.lo
        assert self.lo<=self.hi
    def __add__(self,o): return Interval(self.lo+o.lo,self.hi+o.hi)
    def __sub__(self,o): return Interval(self.lo-o.hi,self.hi-o.lo)
    def __mul__(self,o):
        v=[i*j for i,j in product((self.lo,self.hi),(o.lo,o.hi))]
        return Interval(min(v),max(v))
    def __repr__(self): return f'[{float(self.lo):.9g}, {float(self.hi):.9g}]'

def witness(path):
    with open(path) as data:
        n,k=map(int,next(data).split())
        raw=[list(map(int,next(data).split())) for _ in range(3)]
        rows=[list(map(int,next(data).split())) for _ in range(n)]
        X=[p[4:] for p in rows]
        B=[p[1:4] for p in rows]
        # R=B-MX in units 1/S^2. Bound every entry before forming the norm.
        R=[[p[j+1]*S-p[0]*p[j+4] for j in range(3)] for p in rows]
        dr=[[err*(S+abs(v)) for v in x] for x in X]
        seen=set()
        for _ in range(k):
            i,*edges=map(int,next(data).split())
            assert i not in seen and len(edges)%2==0
            seen.add(i)
            for y,c in zip(edges[::2],edges[1::2]):
                for j in range(3):
                    R[y][j]+=c*X[i][j]
                    dr[y][j]+=err*abs(X[i][j])
        assert all(i in seen or x==[0]*3 for i,x in enumerate(X))
    bound=10*sum((abs(r)+e)**2 for a,b in zip(R,dr) for r,e in zip(a,b))
    def entry(i,j):
        # bare + B^t X + X^t R, plus the omitted R^t M^-1 R.
        v=raw[i][j]*S**2
        e=err*S**2
        for x,b,r,d in zip(X,B,R,dr):
            v+=b[i]*x[j]*S+x[i]*r[j]
            e+=err*abs(x[j])*S+abs(x[i])*d[j]
        return Interval(F((v-e)*S-bound,S**4),F((v+e)*S+bound,S**4))
    return [[entry(i,j) for j in range(3)] for i in range(3)]

def corner(u,g,v):
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'rows'
        subprocess.check_output([exe,'--scatter','--length','64','--radius','21',
          '--verify-ball','16','--interaction',str(u),'--potential',v,'--coupling',g,'--witness',str(f)])
        return witness(f)

def cof(A):
    return A[1][1]*A[2][2]-A[1][2]*A[2][1]
def det(A):
    a,b,c=A
    return a[0]*cof(A)-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])

def check():
    g0,g1='2.389','2.390'
    v0,v1='2.9288','2.9290'
    def box(u):
        A=corner(u,g0,v0)
        B=corner(u,g1,v1)
        return [[Interval(a.lo,b.hi) for a,b in zip(x,y)] for x,y in zip(A,B)]
    Z=box(0)
    assert Z[1][1].hi<0 and cof(Z).lo>0
    lo=det(corner(0,g1,v0))
    hi=det(corner(0,g0,v1))
    assert lo.hi<0<hi.lo
    print('u=0 det at high g, low V and low g, high V',lo,hi,'cofactor box',cof(Z))
    M=box(1)
    assert det(M).lo>0
    def numerator(g,v):
        A=corner(1,g,v)
        return Interval(v)*det(A)-Interval(g)*Interval(g)*cof(A)
    left,right=numerator(g0,v1),numerator(g1,v0)
    assert left.hi<0<right.lo
    print('u=1 det box',det(M),'numerator at low g, high V and high g, low V',left,right)

# Check the small spectral bounds by exact positive pivots in a rational basis.
# Scale ket z by d**(n2+n3); store the similarity transform D^-1 H D.
def pivots():
    c=F(3,10)
    a=1+c*c
    d2=1-c*c
    f=1-F(1,20)/a
    def check(indices,shift,flip):
        M=[]
        for i in indices:
            row=[]
            for j in indices:
                x=F(0)
                if i==j:
                    x+=2*[0,d2,c*c,1][i%4]
                    x+=8*[0,1,c*c,a][i//2]
                    if i>=4: x+=8*f*(1-c)
                    if i==7: x-=8
                    x-=shift
                if (i^j)==3 and i%4 in (1,2):
                    x-=2*c*(d2 if i%4==1 else 1)
                if (i^j)==6 and i//2 in (1,2):
                    x-=8*c
                if flip and (i^j)==1: x-=F(5,2)
                # D^-1 w and w^T D for the occupied two-label block.
                if i in (3,5,6) and j in (3,5,6):
                    x-=8*{3:1,5:-c,6:c*c/d2}[i]*{3:d2,5:-c*d2,6:c*c*d2}[j]
                row.append(x)
            M.append(row)
        for k in range(len(M)):
            assert M[k][k]>0
            for i in range(k+1,len(M)):
                ratio=M[i][k]/M[k][k]
                for j in range(k+1,len(M)):
                    M[i][j]-=ratio*M[k][j]
    check(range(1,8),F('1.755'),False)
    check(range(8),F('1.975')-8*(1-c)**2*f,True)
    check(range(4,8),F('1.975'),True)
    # Upper bound on the decaying surface Green function at E+0.1.
    r=F('.319')
    assert r+1/r < F('3.455') and 2*r < F('.675')
    print('Exact gap and Schur tests passed')

if __name__=="__main__":
    pivots()
    check()
