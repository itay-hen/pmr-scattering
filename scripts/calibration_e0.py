"""Run from general/ with path to data directory. Control checks using uPMR."""
import numpy as np,sys,subprocess,csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from scipy.special import roots_legendre
from math import pi,erf,exp,sqrt
out=Path(sys.argv[1])
g,V,J=1.6924444599497641,4.456277897956238,0.9306341361690135
def amplitude(u,g,V,J,E,d):
    cmd=['./upmr','--scatter','--target','ring','--length',48,'--radius',21,'--interaction',u,'--coupling',g,'--potential',V,'--hop',J,'--energy',E,'--verify-ball',d]
    line=subprocess.check_output(list(map(str,cmd)),text=True).splitlines()[-1]
    return complex(*map(float,line.split()[1:3]))
def point(args):
    a,b=[amplitude(u,*args) for u in (1,6.5)]
    return (abs(a)**2+abs(b-1)**2)/2, (a-1).conjugate()*(b-1)+a.conjugate()*b
x,p=roots_legendre(32)
x*=5;p*=5*np.exp(-x*x/2)/(sqrt(2*pi)*erf(5/sqrt(2)))
x/=sqrt(1-10*exp(-12.5)/(sqrt(2*pi)*erf(5/sqrt(2))))
with ThreadPoolExecutor(4) as pool, (out/'calibration.csv').open('w') as f:
    w=csv.writer(f);w.writerow('sigma shift_sigma2 direct joint scaled_joint'.split())
    for s in [.0003,.001,.003,.01]:
        for shift in (0,4.391):
            y,h=np.array(list(pool.map(point,[(g,V+shift*s*s,J,e,13) for e in s*x]))).T
            q=abs(p@h)**2
            joint=q/(2*(1+sqrt(1-q)))
            w.writerow([s,shift,p@y.real,joint,joint/s**4]);f.flush()
with ThreadPoolExecutor(4) as pool,(out/'continuation_check.csv').open('w') as f:
    w=csv.writer(f);w.writerow('J g V error13'.split())
    a=list(csv.DictReader(open(out/'branches.csv')))
    args=[(float(r['g']),float(r['V']),float(r['J']),0,13) for r in a]
    for (G,W,H,_,_),(y,h) in zip(args,pool.map(point,args)):
        w.writerow([H,G,W,y]);f.flush()
