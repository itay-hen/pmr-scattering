"""Reproduce all scattering runs. Run inside general after make."""
from pathlib import Path
import subprocess, csv, time, sys
dest=Path(sys.argv[1])
dest.mkdir(parents=True,exist_ok=True)
def cases():
    for L in (5,7,9,10,16,32,64,128,256):
        for u in (0,1):
            yield 'size',L,u,2.923,-1.8,14,22 if L<=64 else 18,320000 if L<128 else 128000
    for u in (0,1):
        for V in [2.86,2.89,2.905,2.910,2.913,2.917,2.919,2.9214,2.925,2.929,2.933,2.940,2.96,2.98]:
            yield 'gate',32,u,V,-1.8,14,20,96000
    for k in (0,6,12,18,24):
        yield 'tail',9,1,2.923,-1.8,14,k,640000
    for u in (0,1):
        for radius in [6,10,18]:
            yield 'radius',32,u,2.923,-1.8,radius,22,320000
        yield 'large',1024,u,2.923,-1.8,14,14,64000
        for E in [-1.89,-1.85,-1.82,-1.812,-1.808,-1.804,-1.802]:
            yield 'energy',32,u,2.923,E,14,20,96000
        yield 'repeat',64,u,2.923,-1.8,14,24,960000

def run():
    with open(dest/'scan.csv','w') as out:
        writer=None
        for seed,(tag,L,u,V,E,M,k,n) in enumerate(cases(),7101):
            cmd=['./upmr','--scatter','--length',L,'--interaction',u,'--potential',V,
                 '--energy',E,'--coupling',2.4,'--radius',M,'--tail',k,
                 '--sweeps',n,'--bins',32,'--seed',seed,'--check',5000]
            cmd=list(map(str,cmd))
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
if __name__=='__main__': run()
