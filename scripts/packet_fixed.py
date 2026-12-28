"""Packets centered at the fixed-target merger (J=0.75). Run from patched uPMR general/:
python3 PATH/packet_fixed.py OUT.  Adapted from packet_e0.py; the energy grid is translated
to the merger energy and the same g,V apply at every energy."""
import numpy as np,sys,csv,subprocess
from pathlib import Path
from scipy.optimize import brentq
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
out=Path(sys.argv[1]); out.mkdir(exist_ok=True)
J=.75
G0,V0,E0=1.6394722115624436,5.3480533119368605,-0.5596545525425474   # depth-13 fold, as printed by probe.py
SHIFT=4.9459   # -d2/(beta-alpha), midpoint of the enclosure in fixed_cert.log
@lru_cache(None)
def up(u,g,V,E,d):
    g,V,E=float(g),float(V),float(E)
    cmd=['./upmr','--scatter','--target','ring','--length',48,'--radius',21,'--interaction',u,
         '--coupling',repr(g),'--potential',repr(V),'--hop',J,'--energy',repr(E),'--verify-ball',d]
    lines=subprocess.check_output(list(map(str,cmd)),text=True).splitlines()
    a,b,T,P,C=map(float,lines[-1].split()[1:])
    assert abs(a*a+b*b-T)<5e-14 and abs(T+(a-1)**2+b*b-1)<1e-13
    return complex(a,b),P,C,float(lines[-3].split('=')[-1])
def gate(x,d):
    if x==0:return G0,V0
    c=V0-1.29576*x
    return G0+x,brentq(lambda v:up(1,G0+x,v,E0,d)[1],c-.03,c+.03,xtol=2e-14)
def grid(s,n):
    if s==0:return np.zeros(1),np.ones(1)
    x,p=np.polynomial.legendre.leggauss(n)
    x*=5; p*=np.exp(-x*x/2); p/=sum(p)
    return s*x/np.sqrt(p@(x*x)),p
raw=open(out/'amplitudes.csv','w',newline=''); amp=csv.writer(raw)
amp.writerow('x,g,V,E0,rms,d,n,E,weight,t1real,t1imag,t2real,t2imag,resid1,resid2'.split(','))
tab=open(out/'packets.csv','w',newline=''); writer=csv.writer(tab)
writer.writerow('x,g,V,E0,rms,d,n,T1,R2,port,joint,arms,resolved,overlapRe,overlapIm,maxResidual'.split(','))
pool=ThreadPoolExecutor(6)
def packet(z,x,s,d,n,save=True):
    energies,p=grid(s,n)
    vals=list(pool.map(lambda e:[up(u,*z,E0+e,d) for u in [1,6.5]],energies))
    a,b=np.array([[v[0] for v in row] for row in vals]).T
    h=(a-1).conj()*(b-1)+a.conj()*b
    T=p@abs(a)**2; R=p@abs(b-1)**2
    overlap=p@h; q=abs(overlap)**2
    joint=q/(2*(1+np.sqrt(1-q)))
    q2=np.minimum(abs(h)**2,1)
    resolved=p@(q2/(2*(1+np.sqrt(1-q2))))
    arms=(1-abs(p@(a-b)))/2; port=(T+R)/2
    assert -2e-15<=joint<=resolved+2e-15 and resolved<=arms+2e-15 and arms<=port+2e-15
    if save:
        for e,w,((t1,_,_,r),(t2,_,_,t)) in zip(energies,p,vals):
            amp.writerow([x,*z,E0,s,d,n,E0+e,w,t1.real,t1.imag,t2.real,t2.imag,r,t])
        writer.writerow([x,*z,E0,s,d,n,T,R,port,joint,arms,resolved,overlap.real,overlap.imag,max(v[-1] for pair in vals for v in pair)])
        tab.flush();raw.flush()
    print(x,s,d,n,'direct',port,'joint',joint,'arms',arms,'resolved',resolved,flush=True)
    return port,joint,resolved,T,R
z=(G0,V0)
for s in [0,.00001,.00003,.0001,.0003,.001,.003,.005,.01,.02,.03]:
    packet(z,0,s,13,40)
for s in [.0001,.001,.01,.03]:
    packet(z,0,s,13,72)
    packet(z,0,s,15,40)
for x in [.0025,.005,.01,.02,.04,.06,.08,.10,-.02,-.04,-.08]:
    a=gate(x,13)
    for s in [0,.00001,.0001,.001]:
        packet(a,x,s,13,32)
# width-dependent gate shift
with (out/'calibration.csv').open('w') as f:
    w=csv.writer(f); w.writerow('sigma shift_sigma2 direct joint scaled_joint resolved'.split())
    for s in [.0003,.001,.003,.01]:
        for shift in (0,SHIFT):
            port,joint,res,_,_=packet((G0,V0+shift*s*s),0,s,13,40,save=False)
            w.writerow([s,shift,port,joint,joint/s**4,res])
# finite-difference check of the enclosed Taylor coefficients (not used in the enclosure)
def uw(e,d=15):
    t1=up(1,G0,V0,E0+e,d)[0]; t2=up(6.5,G0,V0,E0+e,d)[0]
    return np.array([(t1/(1j*(1-t1))).real,(1j*(1-t2)/t2).real])
h=2e-3
m2,m1,c0,p1,p2=[uw(k*h) for k in (-2,-1,0,1,2)]
d1=(m2-8*m1+8*p1-p2)/(12*h); d2=(-m2+16*m1-30*c0+16*p1-p2)/(12*h*h)/2
hv=1e-4
def uwV(dv):
    t1=up(1,G0,V0+dv,E0,15)[0]; t2=up(6.5,G0,V0+dv,E0,15)[0]
    return np.array([(t1/(1j*(1-t1))).real,(1j*(1-t2)/t2).real])
dV=(uwV(hv)-uwV(-hv))/(2*hv)
with (out/'taylor_check.txt').open('w') as f:
    print('u1 w1',*d1,'u2 w2',*d2,'alpha beta',-dV[0],dV[1],file=f)
pool.shutdown(); raw.close(); tab.close()
