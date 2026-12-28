"""Worm measurements along two compensation curves from bulk_fold.py."""
import csv,subprocess,sys
from pathlib import Path
def run(dest,precision=True):
    base,samples,depth,name=((8800,256000,18,'tangent_precision') if precision
        else (8700,192000,14,'tangent_checks'))
    path=dest/name
    path.mkdir(exist_ok=True)
    rows=list(csv.DictReader(open(dest/'tangent.csv')))
    assert len(rows)==24
    with open(path/'summary.csv','w') as out:
        writer=csv.writer(out)
        writer.writerow(['branch','offset','decision_error','decision_se','deterministic','z'])
        for i,r in enumerate(rows):
            if float(r['offset']) not in [.02,.04,.08]:continue
            P=var=0
            for u in (1,6.5):
                seed=base+2*i+int(u>1)
                cmd=list(map(str,['./upmr','--scatter','--target','ring','--length',48,'--hop',r['J'],
                    '--interaction',u,'--coupling',r['g'],'--potential',r['V'],'--energy',0,
                    '--seed',seed,'--sweeps',samples,'--check',3000,'--tail',depth,'--bins',32]))
                log=subprocess.check_output(cmd,text=True)
                (path/f'{seed}.log').write_text('# '+' '.join(cmd)+'\n'+log)
                t,err=next(map(float,l.split()[2:]) for l in log.splitlines() if
                         l.startswith('RESULT T ' if u==1 else 'RESULT R '))
                P+=t/2
                var+=(err/2)**2
            expected=float(r['error'])
            writer.writerow([r['branch'],r['offset'],P,var**.5,expected,(P-expected)/var**.5])
            out.flush()
if __name__=='__main__':
    run(Path(sys.argv[1]),False)
    run(Path(sys.argv[1]))
