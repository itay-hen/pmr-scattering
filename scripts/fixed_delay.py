from delay import *
def calc(row):
    E,j,g,V=[float(row[k]) for k in ['E','branch','g','V']]
    d=13; J=.75
    def f(x):return uv(*x,J,E,d)
    r=root(f,[g,V],tol=1e-11)
    assert max(abs(r.fun))<1e-9
    g,V=r.x
    h=1.e-4
    a,b,c,e=[uv(g,V,J,E+h*q,d) for q in (-2,-1,1,2)]
    u,w=(a-8*b+8*c-e)/(12*h)
    x,p=roots_legendre(32);x*=5;p*=np.exp(-x*x/2);p/=sum(p)
    a,b=np.array([amp(g,V,J,E+k,10) for k in .01*x/np.sqrt(p@(x*x))]).T
    q=abs(p@((a-1).conj()*(b-1)+a.conj()*b))**2
    return [J,E,int(j),g,V,u,w,u+w,(u*u+w*w)/2,p@(abs(a)**2+abs(b-1)**2)/2,q/(2*(1+np.sqrt(1-q)))]
rows=list(csv.DictReader(open(out/'fixed_curve.csv')))
with ThreadPoolExecutor(4) as pool,(out/'fixed_delay.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow('J E branch g V u1 w1 d1 A direct joint'.split())
    for r in pool.map(calc,rows):
        writer.writerow(r);f.flush()
