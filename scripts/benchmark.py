"""Run in uPMR general/, after applying audit.patch."""
import csv,sys,subprocess
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path.cwd()/'tests'))
import bulk_ed
out=Path(sys.argv[1])
g,V,J=1.6924444599497641,4.456277897956238,0.9306341361690135
def native(L,U,E,g,V,J,d=15,limit=False):
    args=['./upmr','--scatter','--target','ring','--length',L,'--interaction',U,
         '--energy',E,'--coupling',g,'--potential',V,'--hop',J,'--verify-ball',d,'--radius',21]
    if limit:args.extend(['--limit',2])
    r=subprocess.check_output(list(map(str,args)),text=True).splitlines()
    a,b,T,P,C=map(float,r[-1].split()[1:])
    return complex(a,b),float(r[-3].split('=')[-1])
with (out/'ed.csv').open('w') as f:
    w=csv.writer(f);w.writerow('L U E depth t_re t_im ED_re ED_im abs_difference residual'.split())
    for L in (7,8):
        for U in (1,6.5):
            for E in (-.05,0,.05):
                m=bulk_ed.modes(L,U,E,J)
                t=bulk_ed.trans(m,g,V,E)
                for d in (10,15,18):
                    v,b=native(L,U,E,g,V,J,d)
                    w.writerow([L,U,E,d,v.real,v.imag,t.real,t.imag,abs(v-t),b]);f.flush()
with (out/'control.csv').open('w') as f:
    w=csv.writer(f);w.writerow('sector depth T1 R2 error'.split())
    for limit in (False,True):
        for d in (11,14,17):
            a,b=[native(48,U,0,g,V,J,d,limit)[0] for U in (1,6.5)]
            w.writerow(['pair' if limit else 'full',d,abs(a)**2,abs(b-1)**2,(abs(a)**2+abs(b-1)**2)/2])
with (out/'packet_replay.csv').open('w') as f:
    w=csv.writer(f);w.writerow('rms n d direct full energyfirst mode1'.split())
    # Independent integration over a normalized Gaussian via scipy, wider grid.
    from scipy.special import roots_legendre
    from concurrent.futures import ThreadPoolExecutor
    from math import sqrt,exp,pi,erf
    x,p=roots_legendre(56)
    x*=5
    p*=5*np.exp(-x*x/2)/(sqrt(2*pi)*erf(5/sqrt(2)))
    assert abs(p.sum()-1)<1e-13
    x/=sqrt(1-10*exp(-12.5)/(sqrt(2*pi)*erf(5/sqrt(2))))
    def point(E):
        a,b=[native(48,U,E,g,V,J,14)[0] for U in (1,6.5)]
        return (abs(a)**2+abs(b-1)**2)/2, (a-1).conjugate()*(b-1)+a.conjugate()*b
    def err(q):return q/(2*(1+np.sqrt(1-q)))
    with ThreadPoolExecutor(4) as pool:
        for s in [.001,.01,.03]:
            y,h=np.array(list(pool.map(point,s*x))).T
            q=abs(p@h)**2
            w.writerow([s,len(x),14,p@y.real,err(q),p@err(abs(h)**2),q/2]);f.flush()
