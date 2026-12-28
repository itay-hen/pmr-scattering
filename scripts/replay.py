from delay import *
with ThreadPoolExecutor(4) as pool, (out/'packet_compare.csv').open('w') as f:
    writer=csv.writer(f);writer.writerow('J E g V width d n direct joint'.split())
    for J,E,g,V in [(.75,-.5596545525425474,1.6394722115624436,5.3480533119368605),(.75,0,2.0331109689169873,4.243061519917134),(.895,0,1.8491295571956172,4.307876000010123),(.9306341361690135,0,1.6924444599497641,4.456277897956238)]:
        for d,n in [(10,32),(13,40)]:
            x,p=roots_legendre(n)
            x*=5;p*=np.exp(-x*x/2);p/=sum(p)
            a,b=np.array(list(pool.map(lambda k:amp(g,V,J,E+k,d),.01*x/np.sqrt(p@(x*x))))).T
            q=abs(p@((a-1).conj()*(b-1)+a.conj()*b))**2
            writer.writerow([J,E,g,V,.01,d,n,p@(abs(a)**2+abs(b-1)**2)/2,q/(2*(1+np.sqrt(1-q)))])
            f.flush()
