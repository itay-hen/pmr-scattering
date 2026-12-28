"""Continuation and candidate fold using uPMR's deterministic residual mode."""
import subprocess
import csv
import numpy as np
from scipy.optimize import root,brentq

def matrix(u,g,v,h,d,w=0):
    cmd=['./upmr','--scatter','--target','ring','--length',48,'--radius',18,
         '--interaction',u,'--potential',v,'--coupling',g,'--hop',h,'--verify-ball',d,'--three',w if w is not None else 0]+(['--limit',2] if w is None else [])
    lines=subprocess.run(list(map(str,cmd)),text=True,capture_output=True)
    if lines.returncode: raise ValueError(lines.stderr)
    r=lines.stdout.splitlines()
    return np.array(r[-2].split()[1:],float).reshape(3,3),float(r[-3].split('=')[-1])

def equations(x,h,d,w=0):
    g,v=x
    a,e=matrix(1,g,v,h,d,w)
    b,l=matrix(6.5,g,v,h,d,w)
    return np.array([np.linalg.eigvalsh(a)[-1],v-g*g*np.linalg.inv(b)[0,0]])
def solve(x,h,d,w=0):
    r=root(lambda y:equations(y,h,d,w),x,tol=1e-10)
    if np.linalg.norm(r.fun)>1e-7: raise ValueError('no convergence')
    return r.x
def gate(g,V,h,d,w=0):
    def det(v):return np.linalg.eigvalsh(matrix(1,g,v,h,d,w)[0])[-1]
    return brentq(det,V-.02,V+.02,xtol=1e-10)
def fold(y,d,step=2.e-5):
    def f(z):
        x=z[:2]
        def f2(vec):return equations(vec,z[-1],d)
        base=f2(x)
        jac=np.array([(f2(x+delta)-f2(x-delta))/(2*step) for delta in np.eye(2)*step])
        return [*base,np.linalg.det(jac)]
    r=root(f,y,tol=1.e-8,options={'eps':1e-11})
    assert np.linalg.norm(r.fun)<1e-6
    print('fold estimate',d,*r.x,flush=True)
    return r.x
if __name__=='__main__':
    for start in [[1.21675,5.29079],[2.03311,4.24306]]:
        for w in [0,4,16]:
            try:
                x=solve(start,.75,9,w)
                print('J=.75 W=',w,*x,flush=True)
                for g in np.round(x[0]+np.array([-.002,.002]),4):
                    print('bracket',g,gate(g,x[1],.75,9,w),flush=True)
                start=x
            except ValueError as e: print(e)
    y=[1.68,4.48,.93]
    for d in [6,8,10]:
        y=fold(y,d)
