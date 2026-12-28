"""Check all packet summaries from the saved native uPMR amplitudes."""
import csv, numpy as np
from collections import defaultdict
key=lambda r:tuple(float(r[t]) for t in ('x','g','V','J','rms','d','n'))
groups=defaultdict(list)
for r in csv.DictReader(open('data/amplitudes.csv')):
    groups[key(r)].append([float(r[t]) for t in ['E','weight','t1real','t1imag','t2real','t2imag']])
n=0
for r in csv.DictReader(open('data/packets.csv')):
    e,p,a,b,c,d=np.array(groups.pop(key(r))).T
    n+=1
    assert abs(sum(p)-1)<3e-15 and abs(e@p)<1e-15
    assert abs((e**2)@p-float(r['rms'])**2)<1e-16
    t=a+1j*b; s=c+1j*d
    h=(1+np.conj(2*t-1)*(2*s-1))/2
    assert max(abs(h.real-abs(h)**2))<1e-13
    direct=p@(abs(t)**2+abs(s-1)**2)/2
    q=abs(p@h)**2
    joint=q/(2*(1+np.sqrt(1-q)))
    def density(z):
        m=np.array([z-1,z])
        return (m*p)@m.conj().T
    arms=.5-.25*sum(abs(np.linalg.eigvalsh(density(t)-density(s))))
    assert abs(direct-float(r['port']))<1e-14
    assert abs(joint-float(r['joint']))<1e-14
    assert abs(arms-float(r['arms']))<1e-14
assert not groups and n==63
print(n,'settings verified')
