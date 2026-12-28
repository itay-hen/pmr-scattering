"""Regression tests and deterministic checks for the native scattering mode."""
from pathlib import Path
import numpy as np
import sys,subprocess
from scatter_ed import modes, trans

exe=sys.argv[1] if len(sys.argv)>1 else './upmr'

def call(*args):
    cmd=[exe,'--scatter',*map(str,args)]
    return subprocess.check_output(cmd,text=True).splitlines()

def ball(g,V,u,k=16):
    lines=call('--length',64,'--interaction',u,'--coupling',g,'--potential',V,
               '--verify-ball',k,'--radius',k+3)
    error=float(lines[0].split('error_sigma=')[1])
    v=np.sqrt(4-1.8**2)
    A=np.zeros((4,4),complex)
    A[0,0]=V+1j*v
    A[0,1]=A[1,0]=g
    A[1:,1:]=np.array(lines[1].split()[1:],float).reshape(3,3)
    D=np.linalg.inv(A)
    t=1j*v*D[0,0]
    assert abs(t-complex(*map(float,lines[-1].split()[1:3])))<1.e-9
    prod=np.linalg.norm(D[1:,1:],2)*error
    err=v*np.linalg.norm(D[0,1:])**2*error/(1-prod) if prod<1 else np.inf
    print(f'ball k={k} u={u} g={g} V={V} T={abs(t)**2:.13g} abs_amp_error={err:.4g}',lines[0],flush=True)

def certificate():
    c=.3
    d=np.sqrt(1-c*c)
    a=1+c*c
    def mat(v):
        q=np.zeros((4,4))
        q[1:3,1:3]=np.outer(v,v)
        q[3,3]=np.dot(v,v)
        return q
    A=np.kron(np.eye(2),mat([d,-c]))
    B=np.kron(mat([1,-c]),np.eye(2))
    P=A@B@A-c*c*A
    f=1-.05/a
    H=8*(.25*A+B-P+np.diag([0]*4+[.7*f]*4))
    M=H-2.5*np.kron(np.eye(4),[[0,1],[1,0]])
    gap=np.linalg.eigvalsh(H)[1]
    cost=min(np.linalg.eigvalsh(M)[0]+3.92*f,np.linalg.eigvalsh(M[4:,4:])[0])
    x=gap+1.8-.1
    r=(x-np.sqrt(x*x-4))/2
    slack=cost+1.8-.1-3-2*r
    print('gap, cost, Schur slack at shift 0.1',gap,cost,slack)
    assert slack>0 and gap>1.75

def test():
    certificate()
    for u in (0,1):
        for k in [18,0]:
            lines=call('--length',7,'--interaction',u,'--tail',k,'--sweeps',96000,
                       '--check',2000,'--seed',89+u)
            stats={f:tuple(map(float,(val,err))) for _,f,val,err in
                [l.split() for l in lines if l.startswith('RESULT')]}
            ref=trans(*modes(7,.3,8,.25,u,-1.8,2.4),-1.8,2.4,2.923)
            assert abs(stats['T'][0]+stats['R'][0]-1)<1e-10
            if k:
                for field,exact in [('t_re',ref.real),('t_im',ref.imag)]:
                    value,err=stats[field]
                    assert abs(value-exact)<6*err+1e-10
            else:
                # Compare the direct tail-free kernel with the contracted estimator.
                # The nonlinear resonance fit is unstable for a very noisy kernel.
                batch=np.array([l.split()[2:] for l in lines if l.startswith('BATCH')],float)
                delta=batch-contracted
                assert np.all(abs(delta.mean(0))<6*delta.std(0,ddof=1)/np.sqrt(len(delta))+1e-9)
            if k: contracted=np.array([l.split()[2:] for l in lines if l.startswith('BATCH')],float)
        print('physical ED and tail check passed, u=',u,flush=True)
    lines=call('--length',7,'--coupling',0,'--sweeps',64,'--potential',0)
    assert 'RESULT T 1 0' in lines
    for bad in (['--interaction','1.1'],['--potential','3.5'],['--energy','-1.3']):
        assert subprocess.run([exe,'--scatter',*bad],capture_output=True).returncode!=0
    for u in (0,1):
        for g,V in [(2.4,2.923),(2.389461599,2.928909748)]:
            ball(g,V,u,18)

if __name__=='__main__': test()
