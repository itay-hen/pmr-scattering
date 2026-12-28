"""Run physical-spin, truncation and nonzero three-body checks on uPMR."""
import csv,subprocess,sys
from pathlib import Path
import numpy as np
def record(dest,L,u,g,V,w,seed,K,n,tag,**extra):
    cmd=['./upmr','--scatter','--target','ring','--length',L,'--hop',.75,
         '--coupling',g,'--potential',V,'--interaction',u,'--three',w,
         '--seed',seed,'--sweeps',n,'--check',2000,'--tail',K,'--bins',32]
    for key,value in extra.items(): cmd.extend(['--'+key,value])
    cmd=list(map(str,cmd))
    log=subprocess.check_output(cmd,text=True)
    (dest/f'{seed}.log').write_text('# '+' '.join(cmd)+'\n'+log)
    d=dict(tag=tag,L=L,u=u,g=g,V=V,w=w,seed=seed,K=K,n=n)
    for l in log.splitlines():
        if l.startswith('RESULT'):
            _,f,t,e=l.split()
            d[f]=float(t)
            d[f+'_se']=float(e)
    assert abs(d['T']+d['R']-1)<1e-11
    return d

def run(dest):
    refs=list(csv.DictReader(open(dest/'physical.csv')))
    runs=[]
    seed=8500
    checks=dest/'checks'
    checks.mkdir(exist_ok=True)
    for r in refs:
        L,u,w,g,V=int(r['L']),float(r['U']),float(r['three']),float(r['g']),float(r['V'])
        seed+=1
        d=record(checks,L,u,g,V,w,seed,10,128000,'ed')
        for part in ['re','im']:
            f='t_'+part
            d['ref_'+part]=r[part]
            d['z_'+part]=(d[f]-float(r[part]))/d[f+'_se']
        runs.append(d)
    for u in [1,6.5]:
        for w,g,V in [(4,1.21085,5.29773),(4,2.05730,4.21018),(0,2.04,4.23)]:
            seed+=1
            runs.append(record(checks,64,u,g,V,w,seed,12,192000,'three' if w else 'pair',
                               **({} if w else {'limit':2})))
        for M in [7,18]:
            seed+=1
            runs.append(record(checks,32,u,2.04,4.23,0,seed,12,192000,'radial',radius=M))
        seed+=1
        runs.append(record(checks,2048,u,2.04,4.23,0,seed,11,128000,'repeat'))
    with open(checks/'summary.csv','w') as out:
        writer=csv.DictWriter(out,fieldnames=runs[0].keys())
        writer.writeheader()
        writer.writerows(runs)
    maximum=max(abs(x[f]) for x in runs if x['tag']=='ed' for f in ['z_re','z_im'])
    print('Physical checks',len(refs),'largest discrepancy in reported errors',maximum)
    assert maximum<5
    for c in runs[len(refs):]: print(c['tag'],c['seed'],c['u'],c['T'],c['T_se'])
    for args in (['--energy','1.5'],['--interaction','7.1'],['--limit','1']):
        assert subprocess.run(['./upmr','--scatter','--target','ring',*args],capture_output=True).returncode!=0
if __name__=='__main__':run(Path(sys.argv[1]))
