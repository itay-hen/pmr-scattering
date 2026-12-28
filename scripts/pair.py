"""Fold and curvature tests on the native uPMR ring solver. Run from general/."""
from bulk_roots import matrix
from scipy.optimize import root
import numpy as np
import csv,sys
def scan(w,us,d,start):
    def F(z):
        g,v,j=z
        a,e=matrix(us[0],g,v,j,d,w)
        b,l=matrix(us[1],g,v,j,d,w)
        return np.array([np.linalg.eigvalsh(a)[-1], v-g*g*np.linalg.inv(b)[0,0]])
    def fold(z):
        y=F(z)
        jac=np.array([(F(z+k)-F(z-k))/4e-5 for k in 2e-5*np.eye(3)[:2]])
        return [*y,np.linalg.det(jac)]
    r=root(fold,start,tol=1e-8,options=dict(eps=1e-11))
    if np.linalg.norm(r.fun)>1.e-6:raise ValueError("unresolved root")
    jac=np.array([(F(r.x+k)-F(r.x-k))/4e-5 for k in 2e-5*np.eye(3)])
    dv=-jac[0,0]/jac[1,0]
    a=jac[2,1]-jac[1,1]*jac[2,0]/jac[1,0]
    step=2e-4
    k=step*np.array([1,dv,0])
    bend=(F(r.x+k)+F(r.x-k)-2*F(r.x))/(2*step**2)
    b=bend[1]-jac[1,1]*bend[0]/jac[1,0]
    return [*r.x,dv,a,b,b*b/8]
if __name__=='__main__':
    for d in (10,12):
        print(d,scan(None,(1,6.5),d,[1.74062,4.31432,.98808]))
