"""Native uPMR ring measurements. Run in general with a fresh output directory."""
import csv,sys,time,subprocess
from pathlib import Path

def cases():
    for U in (1,6.5):
        for L in (7,8,9,10,16,32,64,128):
            yield 'size',L,U,2.04,4.23,0,10,128000
        for g,V in [(1.21675,5.29079),(2.03311,4.24306)]:
            yield 'tuned',64,U,g,V,0,12,320000
        for k in (0,6,12):
            yield 'tail',9,U,2.04,4.23,0,k,160000
        for E in (-.45,-.25,-.14,-.09,-.06,-.03,-.015,.015,.03,.06,.09,.12):
            yield 'energy',32,U,2.04,4.23,E,9,64000
        for L in (512,2048):
            yield 'large',L,U,2.04,4.23,0,9,64000
        for V in (4.12,4.18,4.2,4.22,4.24,4.26,4.28,4.32,4.36):
            yield 'gate',32,U,2.04,V,0,9,64000
        yield 'repeat',64,U,2.04,4.23,0,14,480000

def run(dest):
    dest.mkdir(exist_ok=True,parents=True)
    writer=None
    with open(dest/'scan.csv','w') as out:
        for seed,(tag,L,u,g,V,E,k,n) in enumerate(cases(),8201):
            cmd=list(map(str,['./upmr','--scatter','--target','ring','--length',L,'--hop',.75,'--interaction',u,'--coupling',g,'--potential',V,'--energy',E,'--tail',k,'--radius',14,'--sweeps',n,'--bins',32,'--seed',seed,'--check',5000]))
            path=dest/f'{seed}.log'
            if not path.exists():
                start=time.perf_counter()
                log=subprocess.check_output(cmd,text=True)
                path.write_text('# '+' '.join(cmd)+'\n'+log+f'# seconds={time.perf_counter()-start:.6f}\n')
            lines=path.read_text().splitlines()
            assert lines[0]=='# '+' '.join(cmd)
            row=dict(tag=tag)
            for line in lines[1:]:
                if line.startswith('#'):
                    row.update(x.split('=') for x in line.split()[1:])
                elif line.startswith('RESULT'):
                    _,name,val,err=line.split()
                    row[name]=val
                    row[name+'_se']=err
            assert abs(float(row['T'])+float(row['R'])-1)<1e-10
            assert row['app']==row['ret'] and float(row['maxdev'])<1.e-8
            if writer is None:
                writer=csv.DictWriter(out,fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(seed,tag,L,u,V,E,row['T'],row['T_se'],row['seconds'],flush=True)
if __name__=='__main__': run(Path(sys.argv[1]))
