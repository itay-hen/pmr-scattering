"""Run from patched uPMR general/ using python3 PATH/packet_e0.py OUT."""
import numpy as np,sys,csv,subprocess
from pathlib import Path
from scipy.optimize import brentq,root
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
out=Path(sys.argv[1])
out.mkdir(exist_ok=True)
@lru_cache(None)
def up(u,g,V,J,E,d):
    cmd=['./upmr','--scatter','--target','ring','--length',48,'--radius',21,'--interaction',u,
         '--coupling',g,'--potential',V,'--hop',J,'--energy',E,'--verify-ball',d]
    lines=subprocess.check_output(list(map(str,cmd)),text=True).splitlines()
    a,b,T,P,C=map(float,lines[-1].split()[1:])
    assert abs(a*a+b*b-T)<5e-14 and abs(T+(a-1)**2+b*b-1)<1e-13
    return complex(a,b),P,C,float(lines[-3].split('=')[-1])
def par(z,d):
    g,V,J=z
    _,p,c,_=up(1,g,V,J,0,d)
    _,l,k,_=up(6.5,g,V,J,0,d)
    return np.array([p/c,V-g*g*k/l])
def fold(z,d):
    v=par(z,d)
    h=1.e-4
    jac=np.array([(-par(z+2*e,d)+8*par(z+e,d)-8*par(z-e,d)+par(z-2*e,d))/(12*h) for e in h*np.eye(3)[:2]])
    return np.r_[v,np.linalg.det(jac)]
def solve(d,z):
    r=root(lambda z:fold(z,d),z,options={'eps':1e-10},tol=1e-11)
    print(d,r.x.tolist(),r.fun.tolist(),flush=True)
    assert max(abs(r.fun))<5e-8
    return r.x
def gate(z,x,d):
    g,V,J=z
    if x==0:return z
    v=brentq(lambda v:up(1,g+x,v,J,0,d)[1],V-1.237*x-.025,V-1.237*x+.025,xtol=2e-14)
    return g+x,v,J
def grid(s,n):
    if s==0:return np.zeros(1),np.ones(1)
    x,p=np.polynomial.legendre.leggauss(n)
    x*=5
    p*=np.exp(-x*x/2)
    p/=sum(p)
    return s*x/np.sqrt(p@(x*x)),p
raw=open(out/'amplitudes.csv','w',newline='')
amp=csv.writer(raw)
amp.writerow('x,g,V,J,rms,d,n,E,weight,t1real,t1imag,t2real,t2imag,resid1,resid2'.split(','))
tab=open(out/'packets.csv','w',newline='')
writer=csv.writer(tab)
writer.writerow('x,g,V,J,rms,d,n,T1,R2,port,joint,arms,overlapRe,overlapIm,maxResidual'.split(','))
pool=ThreadPoolExecutor(5)
def packet(z,x,s,d,n):
    energies,p=grid(s,n)
    vals=list(pool.map(lambda e:[up(u,*z,e,d) for u in [1,6.5]],energies))
    for e,w,((a,_,_,r),(b,_,_,t)) in zip(energies,p,vals):
        amp.writerow([x,*z,s,d,n,e,w,a.real,a.imag,b.real,b.imag,r,t])
    a,b=np.array([[v[0] for v in row] for row in vals]).T
    T=p@abs(a)**2
    R=p@abs(b-1)**2
    overlap=p@((a-1).conj()*(b-1)+a.conj()*b)
    q=abs(overlap)**2
    joint=q/(2*(1+np.sqrt(1-q)))
    # Energy traced out. Bloch plane coordinates are Re(t),Im(t).
    arms=(1-abs(p@(a-b)))/2
    port=(T+R)/2
    assert -2e-15<=joint<=arms+2e-15 and arms<=port+2e-15
    row=[x,*z,s,d,n,T,R,port,joint,arms,overlap.real,overlap.imag,max(v[-1] for pair in vals for v in pair)]
    writer.writerow(row);tab.flush();raw.flush()
    print(x,s,d,n,'direct',port,'joint',joint,'arms',arms,flush=True)
z=solve(13,[1.69244442,4.45627794,.93063414])
for s in [0,.00001,.00003,.0001,.0003,.001,.003,.005,.01,.02,.03]:
    packet(z,0,s,13,40)
for s in [.0001,.001,.01,.03]:
    packet(z,0,s,13,72)
    packet(z,0,s,15,40)
for x in [.0025,.005,.01,.02,.04,.06,.08,.10,-.02,-.04,-.08]:
    a=gate(z,x,13)
    for s in [0,.00001,.0001,.001]:
        packet(a,x,s,13,32)
pool.shutdown()
raw.close();tab.close()
