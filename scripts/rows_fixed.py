"""Audit uPMR witness entries against local rules. No scattering solver.
Run python3 fixed_rows_e0.py witness, with assertions on. Length 48, radial cutoff 21.
Integers in units of 1e-10. For an irrational entry compare squares exactly.
"""
import sys,math
from pathlib import Path
import cert_fixed as cert
sys.argv.append("--reuse")
if not __debug__: raise RuntimeError("Enable assertions")
folder=Path(sys.argv[1]); base=(folder/'u1_-1.txt.states').read_bytes()
L=48; S=10**10
states=[]
for line in base.decode().splitlines():
    bits,l=line.split()
    assert len(bits)==L and set(bits)<=set('01')
    states.append((int(bits[::-1],2),int(l)))
ids={z:i for i,z in enumerate(states)}
assert len(ids)==len(states)
P={(1,0):0,(2,0):1,(1<<(L-1),0):1,(3,0):2,((1<<(L-1))+1,0):2}
def moves(z):
    b,x=z
    # tuple = (neighbor, numerator before normalization, norm squared divisor)
    for i in range(L):
        j=(i+1)%L
        if ((b>>i)^(b>>j))&1:yield (b^(1<<i)^(1<<j),x),'J',1
    if x==0:
        if b!=1:yield (b^1,0),'g',1
        yield (b,1),'lead',2
    else:
        yield (b,x-1),'lead',2 if x==1 else 1
        yield (b,x+1),'lead',1
def near(y,num,d=1):
    # Test |y-num/sqrt(d)| <= 2 by integer inequalities.
    if num==0: assert y==0
    elif d==1: assert abs(y-num)<=2
    else: assert y>2 and num>0 and d*(y-2)**2<=num**2<=d*(y+2)**2
bonds=lambda b: (b & ((b>>1)|((b&1)<<(L-1)))).bit_count()
def diag(b,x):
    return 8*S*b.bit_count()-U*bonds(b)-E-(V+3*g*(b&1)//2 if x==0 else 0)
def weight(n,d):return {'g':g,'J':J,'lead':S*d}[n]
# Establish support of B directly from all five configurations.
support={}
for z,j in P.items():
    for t,n,d in moves(z):
        if t in P:continue
        key=ids[t],j
        if key in support:
            assert support[key]==(n,d,1) and j==2 and n=='J'
            support[key]=(n,d,2)
        else:support[key]=(n,d,1)
M=max(max(min(i,L-i) for i in range(L) if b>>i&1) for b,x in states)
print('shell',len(states),'ring distance',M,'radial distance',max(x for b,x in states))
assert M<=20 and max(x for b,x in states)<=20
for u in [1,6.5]:
    U=int(S*u)
    for a in range(-1,3):
        f=folder/f'u{u}_{a}.txt'
        assert Path(str(f)+'.states').read_bytes()==base
        J=75*S//100
        g,V,E=[(v+(i==a)*cert.step)*100 for i,v in enumerate(cert.center)]
        H,rows,edges=cert.read(u,a)
        assert len(rows)==len(states)
        for i,b in enumerate([1,2,3]):
            near(H[i][i],-diag(b,0))
        for i,j in [(0,1),(1,0)]:near(H[i][j],2*J,2)
        for i,j in [(1,2),(2,1)]:near(H[i][j],g)
        assert H[0][2]==H[2][0]==0
        active={i for i,j in edges}
        with f.open() as source: assert list(map(int,source.readline().split()))==[len(states),len(active)]
        assert {i for i,j in support}<=active
        for i,(b,x) in enumerate(states):
            assert b and (b,x) not in P and 0<=x<=20
            near(rows[i][0],diag(b,x))
            for j in range(3):
                if (i,j) in support:
                    n,d,count=support[i,j]
                    near(rows[i][j+1],count*weight(n,d),d*(1 if j==0 else 2))
                else: assert rows[i][j+1]==0
            if i not in active:
                assert rows[i][4:]==[0,0,0]
                continue
            for t,n,d in moves((b,x)):
                if t in P:continue
                near(edges.pop((i,ids[t])),weight(n,d),d)
        assert not edges
        print(f.name,'active',len(active),'OK')
