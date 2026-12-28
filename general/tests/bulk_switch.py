"""Corner certificates for bulk perfect discrimination. Uses uPMR's --witness rows."""
import subprocess,sys,tempfile
from pathlib import Path
from fractions import Fraction as F
from functools import lru_cache
from scatter_switch import witness,Interval,det,cof

exe=sys.argv[1] if len(sys.argv)>1 else './upmr'

@lru_cache(None)
def corner(u,g,v,h,w,depth):
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/'rows'
        cmd=[exe,'--scatter','--target','ring','--length',48,'--radius',18,'--verify-ball',depth,
             '--interaction',u,'--hop',h,'--potential',v,'--coupling',g,'--witness',f]+(['--limit',2] if w=='pair' else ['--three',w])
        subprocess.check_output(list(map(str,cmd)))
        return witness(f)

def certify(g0,g1,v0,v1,h='0.75',w='0',depth=11):
    # v0 and v1 are reflection gate estimates at g0 and g1. Bracket each independently.
    endpoints=[(g,format(float(v)-.00001,'.7f'),format(float(v)+.00001,'.7f'))
               for g,v in [(g0,v0),(g1,v1)]]
    lo=endpoints[1][1]
    hi=endpoints[0][2]
    assert F(g1)>F(g0) and F(lo)<F(hi)
    p=8-2*F(h)
    x=p-F('0.1')
    r=F('.18')
    assert r+1/r<x
    shift=F(hi)+F('.1')+2*r
    for adj in [0,1]:
        a=p+F('1.5')*adj-shift
        b=(p+3 if adj else 2*p)-F('1.5')*F(g1)-shift
        assert a>0 and a*b>F(g1)**2
    def at(u,g,v):return corner(u,g,v,h,w,depth)
    def box(u):
        A=at(u,g0,lo)
        B=at(u,g1,hi)
        return [[Interval(a.lo,b.hi) for a,b in zip(x,y)] for x,y in zip(A,B)]
    print('J',h,'three',w,'gates',endpoints,flush=True)
    Z=box(1)
    M=box(6.5)
    print('weak cofactor box',cof(Z),'strong determinant box',det(M))
    assert Z[1][1].hi<0 and cof(Z).lo>0 and det(M).lo>0
    signs=[]
    for g,vmin,vmax in endpoints:
        dl=det(at(1,g,vmin)); dh=det(at(1,g,vmax))
        assert dl.hi<0<dh.lo,(dl,dh)
        def num(v):
            A=at(6.5,g,v)
            return Interval(v)*det(A)-Interval(g)*Interval(g)*cof(A)
        n0,n1=num(vmin),num(vmax)
        print('g',g,'weak det',dl,dh,'strong numerator',n0,n1,flush=True)
        assert n0.lo>0 or n1.hi<0
        signs.append(1 if n0.lo>0 else -1)
    assert signs[0]*signs[1]<0


def robust(g0,g1,l0,r0,l1,r1):
    # Bracket all positive repulsions supported on >=3 labels, by no repulsion
    # and an infinite energy penalty for every N>=3 intermediate state.
    print('Robust box g',g0,g1,'V',l1,r0,flush=True)
    assert F(l1)<F(r1)<F(l0)<F(r0)
    p=F('6.5')
    sh=F(r0)+F('.46')
    assert F('.18')+1/F('.18')<p-F('.1')
    for adj in (0,1):
        a=p+F('1.5')*adj-sh
        b=(p+3 if adj else 2*p)-F('1.5')*F(g1)-sh
        assert a>0 and a*b>F(g1)**2
    def mat(u,g,v,pair):return corner(u,g,v,'0.75','pair' if pair else '0',11)
    def box(u):
        lower=mat(u,g0,l1,True)
        upper=mat(u,g1,r0,False)
        return [[Interval(a.lo,b.hi) for a,b in zip(x,y)] for x,y in zip(lower,upper)]
    low,high=box(1),box(6.5)
    print('weak cofactor range',cof(low),'strong det range',det(high),flush=True)
    assert low[1][1].hi<0 and cof(low).lo>0 and det(high).lo>0
    signs=[]
    for g,l,r in [(g0,l0,r0),(g1,l1,r1)]:
        dl=det(mat(1,g,l,False))
        dr=det(mat(1,g,r,True))
        def num(v,pair):
            A=mat(6.5,g,v,pair)
            return Interval(v)*det(A)-Interval(g)*Interval(g)*cof(A)
        nl,nr=num(l,True),num(r,False)
        print('g',g,'weak det outer tests',dl,dr,'strong numerator tests',nl,nr,flush=True)
        assert dl.hi<0<dr.lo
        assert nl.lo>0 or nr.hi<0
        signs.append(1 if nl.lo>0 else -1)
    assert signs[0]*signs[1]<0

if __name__=='__main__':
    certify('1.215','1.219','5.2928516','5.2881427')
    certify('2.031','2.035','4.2459280','4.2404959')
    robust('1.20','1.225','5.31044','5.31048','5.28105','5.28110')
    robust('2.025','2.08','4.25405','4.25413','4.17922','4.17931')
