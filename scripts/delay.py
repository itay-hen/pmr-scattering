"""From patched general/, python3 /path/to/delay.py DIR. DIR must contain branches.csv."""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import csv,subprocess,sys
from pathlib import Path
import numpy as np
from scipy.optimize import root
from scipy.special import roots_legendre
out=Path(sys.argv[1])
@lru_cache(None)
def amp(g,V,J,E,d):
    res=[]
    for U in (1,6.5):
        cmd=['./upmr','--scatter','--target','ring','--length',48,'--radius',21,'--interaction',U,'--coupling',g,'--potential',V,'--hop',J,'--energy',E,'--verify-ball',d]
        lines=subprocess.check_output(list(map(str,cmd)),text=True).splitlines()
        t=complex(*map(float,lines[-1].split()[1:3]))
        assert abs(t.real-abs(t)**2)<1e-12
        res.append(t)
    return np.array(res)
def uv(g,V,J,E,d):
    a,b=amp(g,V,J,E,d)
    return np.array([a/(1j*(1-a)),1j*(1-b)/b]).real
def delay(args):
    J,branch,g,V,d=args
    def f(x):return uv(*x,J,0,d)
    r=root(f,[g,V],tol=1e-11)
    assert max(abs(r.fun))<1e-9
    g,V=r.x
    k=1e-4
    a,b,c,e=[uv(g,V,J,z*k,d) for z in (-2,-1,1,2)]
    u,w=(a-8*b+8*c-e)/(12*k)
    second=(16*(b+c)-a-e-30*r.fun)/(24*k*k)
    return [J,branch,g,V,d,u,w,u+w,(u*u+w*w)/2,((u+w)**4+sum(second)**2)/4,abs(u+w-sum((c-b)/(2*k)))]
def fold(J,z,d):
    def f(x):
        def fun(q):return uv(*q,J,x[2],d)
        h=2.e-5
        D=np.array([(fun(x[:2]+k)-fun(x[:2]-k))/(2*h) for k in h*np.eye(2)])
        return np.r_[fun(x[:2]),np.linalg.det(D)]
    r=root(f,z,tol=1.e-10,options={'eps':1.e-10})
    print('fold',J,d,r.x.tolist(),r.fun.tolist(),flush=True)
    assert np.linalg.norm(r.fun)<1e-6
    return r.x
def packet(r):
    J,br,g,V,d,*_=r
    x,p=roots_legendre(32)
    x*=5;p*=np.exp(-x*x/2);p/=sum(p)
    a,b=np.array([amp(g,V,J,E,d) for E in .01*x/np.sqrt(p@(x*x))]).T
    h=(a-1).conj()*(b-1)+a.conj()*b
    q=abs(p@h)**2
    return [J,br,g,V,d,.01,p@(abs(a)**2+abs(b-1)**2)/2,q/(2*(1+np.sqrt(1-q)))]
if __name__=='__main__':
    rows=list(csv.DictReader(open(out/'branches.csv')))
    with ThreadPoolExecutor(5) as pool,(out/'delay.csv').open('w') as f:
        w=csv.writer(f);w.writerow('J branch g V depth u1 w1 d1 A B derivative_change'.split(',')[0].split())
        for d in [10,13]:
            args=[(float(r['J']),int(r['branch']),float(r['g']),float(r['V']),d) for r in rows]
            data=[]
            for result in pool.map(delay,args):
                w.writerow(result);f.flush();data.append(result)
            if d==10:
                with (out/'branch_packet.csv').open('w') as z:
                    writer=csv.writer(z);writer.writerow('J branch g V depth width direct joint'.split())
                    for r in pool.map(packet,data):
                        writer.writerow(r);z.flush()
