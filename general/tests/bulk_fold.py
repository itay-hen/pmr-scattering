"""Trace two roots and measure detuning along the reflection curve with native uPMR rows."""
import csv,sys
from pathlib import Path
from bulk_roots import *
def main(dest):
    with open(dest/'branches.csv','w') as f:
        wr=csv.writer(f);wr.writerow(['J','branch','g','V','det_weak','W_strong','sigma_err_weak','sigma_err_strong'])
        roots=[[1.21675,5.29079],[2.03311,4.24306]]
        for h in [.75,.78,.81,.84,.865,.88,.895,.907,.916,.922,.926,.928,.929,.93,.9304,.9306]:
            for k,x in enumerate(roots):
                g,v=roots[k]=solve(x,h,9)
                a,e=matrix(1,g,v,h,11);b,l=matrix(6.5,g,v,h,11)
                wr.writerow([h,k,g,v,np.linalg.det(a),v-g*g*np.linalg.inv(b)[0,0],e,l]);f.flush()
            print(h,*roots,flush=True)
    g0,v0,h0=fold([1.69244,4.45628,.930634],11)
    with open(dest/'tangent.csv','w') as f:
        wr=csv.writer(f);wr.writerow(['J','branch','offset','g','V','det_weak','W_strong','error','sigma_err_weak','sigma_err_strong'])
        for h,gstar,Vstar,branch in [(h0,g0,v0,'tangent'),(.75,2.03311097,4.24306152,'ordinary')]:
            for offset in [0,.0025,.005,.01,.02,.04,.08,-.005,-.01,-.02,-.04,-.08]:
                g=gstar+offset
                v=gate(g,Vstar-1.3*offset,h,10)
                A,e=matrix(1,g,v,h,11);B,l=matrix(6.5,g,v,h,11)
                y=v-g*g*np.linalg.inv(B)[0,0]
                wr.writerow([h,branch,offset,g,v,np.linalg.det(A),y,y*y/(2*(4+y*y)),e,l]);f.flush()
if __name__=='__main__':main(Path(sys.argv[1]))
