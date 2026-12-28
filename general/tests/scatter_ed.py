"""Physical-basis reference using the uPMR ED operator builder, no conditional-label matrices."""
import ed
import numpy as np
import scipy.linalg as la
import scipy.sparse as sp

def physical(L, c, omega, edge, u):
    model = ed.Spec()
    model.comps = [('S',2)]*L
    n, op = ed.build(model)
    spins = np.array([op(1,[('Z',i)]).diagonal().real for i in range(L)])
    p = np.prod(1+c*spins[1:]*spins[:-1],axis=0)/n
    q = []
    for i in range(L):
        flip = op(1,[('X',i)]).real
        cond = p/(p+flip@p)
        q.append(sp.diags(1-cond)-sp.diags(np.sqrt(cond*(1-cond)))@flip)
    a = 1+c*c
    H = edge*q[0]+a*sum(q[1:-1])+q[-1]
    # Local orthogonal projector onto the intersection of two adjacent ranges.
    for i in range(L-1):
        s = c*c / ((1 if i==0 else a)*(1 if i==L-2 else a))
        P = (q[i]@q[i+1]@q[i]-s*q[i])/(1-s)
        assert abs(P@P-P).max()<1e-12
        H -= (u if i==0 else 0. if i==1 else 0.05)*P
    H = omega*H
    assert abs(H@np.sqrt(p)).max()<1e-11
    return H.toarray(), spins[0],p

def modes(L,c,omega,edge,u,E,g):
    H,z,p = physical(L,c,omega,edge,u)
    e,R=la.eigh(H)
    assert abs(e[0])<1e-10 and e[1]>E+2
    Z=R.T@(z[:,None]*R)
    B=np.diag(np.sqrt((e[1:]-E)**2-4))-g*Z[1:,1:]
    w,U=la.eigh(B)
    return w,(Z[0,1:]@U)**2

def trans(w,b,E,g,V):
    v=np.sqrt(4-E*E)
    return 1j*v/(1j*v+V+g*g*(b/(w-V)).sum())

def projected(L,c,omega,edge,u,E,g,limit):
    """Diagnostic projection on <=limit conditional fluctuations in the physical spin basis."""
    from itertools import combinations
    H,z,p=physical(L,c,omega,edge,u)
    model=ed.Spec()
    model.comps=[('S',2)]*L
    _,op=ed.build(model)
    y=np.array([op(1,[('Z',i)]).diagonal().real for i in range(L)])
    y[1:] = (y[1:]-c*y[:-1])/np.sqrt(1-c*c)
    R=np.column_stack([np.sqrt(p)*np.prod(y[list(S)],axis=0)
                       for k in range(1,limit+1) for S in combinations(range(L),k)])
    assert abs(R.T@R-np.eye(R.shape[1])).max()<1e-10
    e,O=la.eigh(R.T@H@R)
    R=R@O
    w,U=la.eigh(np.diag(np.sqrt((e-E)**2-4))-g*(R.T@(z[:,None]*R)))
    return w,((z*np.sqrt(p))@R@U)**2

if __name__=='__main__':
    import csv, sys
    from scipy.optimize import brentq
    out=csv.writer(sys.stdout)
    out.writerow(['L','u','limit','V','t_re','t_im','T','first_zero','first_peak'])
    E,g=-1.8,2.4
    for L in (5,7,8,9,10):
        for u in (0,1):
            for cap in ([1,2,3,4,L] if L==9 else [L]):
                args=L,.3,8,.25,u,E,g
                w,b=modes(*args) if cap==L else projected(*args,cap)
                V=2.923
                t=trans(w,b,E,g,V)
                peak=brentq(lambda v:v+g*g*(b/(w-v)).sum(),w[0]+1.e-9,w[1]-1.e-9)
                out.writerow([L,u,cap,V,t.real,t.imag,abs(t)**2,w[0],peak])
                sys.stdout.flush()
