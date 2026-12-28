"""Full physical-spin reference with uPMR's ED builder and infinite leads."""
import ed
import scipy.sparse as sp
import scipy.linalg as la
import numpy as np

def physical(L,u,hop=.75,w=0):
    model=ed.Spec()
    model.comps=[('S',2)]*L
    dim,op=ed.build(model)
    I=sp.eye(dim,format='csr')
    X=[op(1,[('X',i)]).real for i in range(L)]
    Z=[op(1,[('Z',i)]).real for i in range(L)]
    # CZ-dressed local axes, Z=diag(-1,+1). The vacuum has <Z>=-3/5.
    X=[x@Z[i-1]@Z[(i+1)%L] for i,x in enumerate(X)]
    n=[(I+.6*z-.8*x)/2 for z,x in zip(Z,X)]
    flips=[.6*x+.8*z for z,x in zip(Z,X)]
    plus=[p@f for p,f in zip(n,flips)]
    H=8*sum(n)
    for i in range(L):
        T=plus[i]@plus[i-1].T
        H-=hop*(T+T.T)+u*n[i]@n[i-1]
        if w: H+=w*n[i]@n[i-1]@n[i-2]
    return H.toarray(),Z[0].toarray()

def modes(L,u,E=0,hop=.75,w=0):
    H,Z=physical(L,u,hop,w)
    e,R=la.eigh(H)
    assert abs(e[0])<1e-10 and e[1]>E+2
    Z=R.T@Z@R
    assert abs(Z[0,0]+.6)<1e-10
    return np.diag(np.sqrt((e[1:]-E)**2-4)),(Z[1:,1:]+.6*np.eye(len(e)-1))/.8,Z[1:,0]/.8

def pole(m,g):
    D,J,b=m
    return la.eigvalsh(D-g*J,subset_by_index=[0,0])[0]

def W(m,g,V):
    D,J,b=m
    return V+g*g*b@la.solve(D-g*J-V*np.eye(len(b)),b,assume_a='sym')

def trans(m,g,V,E=0):
    D,J,b=m
    v=np.sqrt(4-E*E)
    A=np.zeros((len(b)+1,)*2,complex)
    A[0,0]=1j*v+V
    A[0,1:]=A[1:,0]=g*b
    A[1:,1:]=V*np.eye(len(b))+g*J-D
    return 1j*v*la.solve(A,np.eye(len(A))[0],assume_a='sym')[0]

if __name__=='__main__':
    import csv,sys
    out=csv.writer(sys.stdout)
    out.writerow(['L','U','three','E','g','V','re','im','T'])
    for w in (0,4):
        for L in ([7,8,9,10] if not w else [7,8]):
            for u in (1,6.5):
                m=modes(L,u,w=w)
                for g,V in [(2.04,4.23),(1.21675,5.29079),(2.03311,4.24306)]:
                    t=trans(m,g,V)
                    out.writerow([L,u,w,0,g,V,t.real,t.imag,abs(t)**2])
