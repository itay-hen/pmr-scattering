"""Independent arithmetic checks on archived uPMR output. Run in the data directory."""
import numpy as np,csv
from pathlib import Path
from math import sqrt
def read(f):return list(csv.DictReader(open(f)))
run=[]
for i,r in enumerate(read('tangent.csv')):
    if float(r['offset']) not in (.02,.04,.08):continue
    val=[];err=[]
    for j in [0,1]:
        seed=8800+2*i+j
        raw=Path('tangent_precision',str(seed)+'.log').read_text().splitlines()
        arrays=lambda name: np.array([[float(a) for a in l.split()[2:]] for l in raw if l.startswith(name+' ')]).reshape(-1,3,3)
        bare=arrays('BARE')[0];b=arrays('BATCH')
        assert len(b)==32 and abs(b.mean(0)-arrays('SIGMA')[0]).max()<1e-13
        # Solve the four coupled contact equations, without cofactors.
        def prob(x):
            M=np.zeros((4,4),complex)
            M[0,0]=float(r['V'])+2j; M[1,0]=M[0,1]=float(r['g'])
            M[1:,1:]=bare+(x+x.T)/2
            t=np.linalg.solve(M,[2j,0,0,0])[0]
            return abs(t-j)**2
        p=prob(b.mean(0))
        s=np.std([prob(np.delete(b,k,0).mean(0)) for k in range(32)])*sqrt(31)
        tag=('T','R')[j]
        y,z=map(float,next(l for l in raw if l.startswith('RESULT '+tag+' ')).split()[2:])
        assert abs(y-p)<1e-13 and abs(z-s)<max(1e-15,s*1.e-5)
        val.append(p);err.append(s)
    y=sum(val)/2;z=np.linalg.norm(err)/2
    run.append((r['branch'],float(r['offset']),y,z,(y-float(r['error']))/z))
    print('MC',*run[-1])
a=read('ed.csv')
for d in (10,15,18):
    print('max ED deviation',d,max(float(r['abs_difference']) for r in a if int(r['depth'])==d))
p=read('data/packets.csv')
for r in read('packet_replay.csv'):
    ref=next(t for t in p if float(t['x'])==0 and t['n']=='40' and t['d']=='13' and r['rms']==t['rms'])
    print('new grid',r['rms'],*[float(r[k])-float(ref[z]) for k,z in [('direct','port'),('full','joint')]])
X=np.genfromtxt('data/amplitudes.csv',delimiter=',',names=True)
def test(g,V,J,E):
    p=8-2*J;x=p-E-.1
    s=V+E+.1+4/(x+np.sqrt(x*x-4))
    return np.minimum((p-s)*(2*p-1.5*g-s)-g*g,(p+1.5-s)*(p+3-1.5*g-s)-g*g),p-s
m,l=test(X['g'],X['V'],X['J'],X['E'])
print('minimum virtual minors (nodes)',m.min(),l.min())
m,l=test(1.69244442+.00025,4.45627794+.00025,.93063414+.00025,.00025)
print('corner',m,l)
m,l=test(1.692445,4.456279,.930635,.151)
print('extended energy window',m,l)
assert min(m,l)>0
for r in p:
    s=float(r['rms'])
    if not s or float(r['x'])!=0 or r['d']!='13' or r['n']!='40':continue
    print('power ratios',s,float(r['port'])/s**2,float(r['joint'])/s**4)
