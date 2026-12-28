"""Convergence and cost of the two evaluations of the virtual resolvent.
Run from general/:  python3 ../scripts/convergence.py OUT
(a) deterministic ball calculation against depth at the fixed-target merger;
(b) worm estimate of the tail against the number K of terms summed deterministically,
    at the same contact and a generic energy E=-0.3."""
import csv,subprocess,sys,time,re
from pathlib import Path
import numpy as np
out=Path(sys.argv[1]); out.mkdir(exist_ok=True)
G,V,J,E=1.6394722115624436,5.3480533119368605,.75,-0.5596545525425474
base=['./upmr','--scatter','--target','ring','--length',48,'--hop',J,'--coupling',G,'--potential',V]
def ball(u,e,d):
    t0=time.time()
    log=subprocess.check_output(list(map(str,base+['--radius',21,'--interaction',u,'--energy',e,'--verify-ball',d])),text=True)
    dt=time.time()-t0
    head=next(l for l in log.splitlines() if l.startswith('# ball'))
    f=dict(re.findall(r'(\w+)=([-\d.e+]+)',head))
    b=list(map(float,log.splitlines()[-1].split()[1:]))
    return int(f['active']),int(f['shell_included']),float(f['error_sigma']),complex(b[0],b[1]),dt
with (out/'convergence.csv').open('w') as f:
    w=csv.writer(f); w.writerow('U depth active shell residual_bound amplitude_change seconds'.split())
    for u in (1,6.5):
        ref=ball(u,E,18)[3]
        for d in range(2,19):
            a,s,r,t,dt=ball(u,E,d)
            w.writerow([u,d,a,s,r,abs(t-ref),dt]); f.flush()
# (c) the same amplitude with the projectile integrated out (independent/target_space.py)
subprocess.check_call([sys.executable,'../independent/target_space.py','chain',str(out/'target_space.csv')],stdout=subprocess.DEVNULL)
tref=ball(6.5,E,18)[3]
E2=-.3; u=6.5; cycles=256000
ref=ball(u,E2,18)[3]
with (out/'worm.csv').open('w') as f:
    w=csv.writer(f); w.writerow('K cycles t_re se_re t_im se_im ref_re ref_im rows seconds'.split())
    for i,K in enumerate([0,2,4,6,8,10,12,14,16,18]):
        t0=time.time()
        log=subprocess.check_output(list(map(str,base+['--interaction',u,'--energy',E2,'--seed',9100+i,'--sweeps',cycles,'--check',3000,'--tail',K,'--bins',32])),text=True)
        dt=time.time()-t0
        g=lambda k:list(map(float,next(l for l in log.splitlines() if l.startswith('RESULT '+k+' ')).split()[2:]))
        rows=int(re.search(r'rows=(\d+)',log).group(1))
        w.writerow([K,cycles,*g('t_re'),*g('t_im'),ref.real,ref.imag,rows,dt]); f.flush()
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.size':8.6,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False,'legend.fontsize':7.8,'xtick.labelsize':7.8,'ytick.labelsize':7.8,'pdf.fonttype':42,'mathtext.fontset':'dejavusans','axes.labelpad':3,'xtick.major.size':3,'ytick.major.size':3})
navy='#183754'; teal='#007d73'; brick='#b54721'
c=np.genfromtxt(out/'convergence.csv',names=True,delimiter=',')
m=np.genfromtxt(out/'worm.csv',names=True,delimiter=',')
ts=np.genfromtxt(out/'target_space.csv',names=True,delimiter=',')
ts=ts[(ts['U']==6.5)&(abs(ts['E']-E)<1e-9)]
fig,ax=plt.subplots(1,3,figsize=(7.04,2.3))
fig.subplots_adjust(left=.085,right=.985,bottom=.2,top=.9,wspace=.47)
for a,l in zip(ax,'abc'):
    a.grid(axis='y',lw=.45,color='#dbe0e6'); a.set_axisbelow(True)
    a.text(-.24,1.03,'('+l+')',transform=a.transAxes,size=9.3,weight='bold',color=navy)
for u,col,mk,name in [(1,teal,'o','$U=1$'),(6.5,brick,'s','$U=6.5$')]:
    r=c[c['U']==u]
    ax[0].semilogy(r['depth'],r['residual_bound'],'-'+mk,color=col,ms=3,lw=1.2,mfc='white',mew=.9,label=name)
    k=r['depth']<18
    ax[0].semilogy(r['depth'][k],r['amplitude_change'][k],':',color=col,lw=1.1)
    if u==6.5: ax[1].loglog(r['active'][k],r['amplitude_change'][k],'-'+mk,color=col,ms=3,lw=1.2,mfc='white',mew=.9,label='Joint space')
ax[0].set(xlabel='Depth $d$',ylabel='Residual bound',xticks=[2,6,10,14,18],ylim=(1e-16,5))
ax[0].legend(loc='lower left',borderaxespad=.2)
terr=abs(ts['t_re']+1j*ts['t_im']-tref); kk=terr>1e-14
ax[1].loglog(ts['configs'][kk],terr[kk],'-D',color=navy,ms=3,lw=1.2,mfc='white',mew=.9,label='Target space')
ax[1].set(xlabel='Number of states',ylabel=r'Error of $t$',ylim=(1e-13,5)); ax[1].legend(loc='lower left',borderaxespad=.2)
for n,e in zip(ts['configs'],terr): print('target space',int(n),e)
se=np.hypot(m['se_re'],m['se_im']); dev=np.hypot(m['t_re']-m['ref_re'],m['t_im']-m['ref_im'])
ax[2].semilogy(m['K'],se,'-o',color=navy,ms=3,lw=1.2,mfc='white',mew=.9,label='Jackknife error')
ax[2].semilogy(m['K'],dev,'x',color=brick,ms=4,mew=1,label='Deviation')
ax[2].set(xlabel='Orders summed exactly, $q_0$',ylabel=r'Error of $t$',xticks=[0,6,12,18])
ax[2].legend(loc='upper right',borderaxespad=.1)
fig.savefig(out/'convergence.pdf')
r=c[c['U']==6.5]
print('error per depth step',np.exp(np.polyfit(r['depth'][2:],np.log(r['residual_bound'][2:]),1)[0]))
print('rows per depth step',np.exp(np.polyfit(r['depth'][4:],np.log(r['active'][4:]),1)[0]))
print('power',np.polyfit(np.log(r['active'][4:]),np.log(r['residual_bound'][4:]),1)[0])
