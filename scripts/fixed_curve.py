from delay import *
def solve(arg):
    E,j,d=arg
    y=(E+.55965455)/.55965455
    g=1.63947221+(-.423 if j==0 else .394)*np.sqrt(y)
    V=5.34805331-1.24*(g-1.63947221)-.59*y
    def f(z):return uv(*z,.75,E,d)
    r=root(f,[g,V],tol=1e-11)
    assert max(abs(r.fun))<1e-8 and ((r.x[0]>1.63947221)==bool(j))
    a,b=amp(*r.x,.75,E,13)
    return [E,j,d,*r.x,(abs(a)**2+abs(b-1)**2)/2]
with ThreadPoolExecutor(4) as pool,(out/'fixed_curve.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow('E branch d g V error13'.split())
    for r in pool.map(solve,[(E,j,10) for E in [0,-.08,-.16,-.24,-.32,-.4,-.46,-.5,-.53,-.55,-.557,-.559,-.5596] for j in range(2)]):
        writer.writerow(r);f.flush()
