"""Run in the results directory. Recompute MC points from the original uPMR runs."""
import numpy as np, csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,LogLocator
mpl.rcParams.update({'font.size':8.6,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False,'legend.fontsize':7.8,'xtick.labelsize':7.8,'ytick.labelsize':7.8,'pdf.fonttype':42,'mathtext.fontset':'dejavusans','axes.labelpad':3,'xtick.major.size':3,'ytick.major.size':3})
navy='#183754'; teal='#007d73'; brick='#b54721'; blue='#4264a5'; gold='#966615'
def rows(f):return list(csv.DictReader(open(f)))
def pair():
    fig,ax=plt.subplots(1,2,figsize=(7.02,2.56))
    fig.subplots_adjust(left=.093,right=.975,bottom=.19,top=.94,wspace=.37)
    for a in ax:
        a.grid(axis='y',lw=.45,color='#dbe0e6')
        a.set_axisbelow(True)
    return fig,ax
def label(ax,c):ax.text(-.19,1.02,'('+c+')',transform=ax.transAxes,size=9.3,weight='bold',color=navy)
fig,(a,b)=pair()
for j,c in enumerate((teal,brick)):
    X,Y=np.array([(float(r['J']),float(r['g'])) for r in rows('branches.csv') if int(r['branch'])==j]).T
    a.plot(np.r_[X,.93063414],np.r_[Y,1.69244442],'-o',color=c,ms=2.6,lw=1.3)
a.plot(.93063414,1.69244442,'D',ms=5.2,color=navy)
a.annotate('Merger',xy=(.928,1.692),xytext=(.828,1.655),arrowprops={'arrowstyle':'->','lw':.8,'color':navy},color=navy)
a.set(xlabel='Target hopping $J$',ylabel='Probe coupling $g$',xlim=(.743,.947),ylim=(1.16,2.1),xticks=[.75,.8,.85,.9,.93])
for branch,c,m,name in [('ordinary',brick,'s',r'$J=0.75$'),('tangent',teal,'o',r'$J=J_*$')]:
    curve=[];mc=[]
    for i,r in enumerate(rows('tangent.csv')):
        if r['branch']!=branch or float(r['offset'])<=0:continue
        x=float(r['offset']);curve.append((x,float(r['error'])))
        if x in (.02,.04,.08):
            vals=[]
            for j,tag in enumerate(['T','R']):
                log=Path(f'tangent_precision/{8800+2*i+j}.log').read_text()
                vals.append([float(y) for y in next(l for l in log.splitlines() if l.startswith('RESULT '+tag+' ')).split()[2:]])
            v,e=np.array(vals).T
            mc.append((x,v.mean(),np.linalg.norm(e)/2))
    xx,yy=np.array(curve).T
    b.loglog(xx,yy,'-',color=c,lw=1.25,label=name)
    x,y,e=np.array(mc).T
    b.errorbar(x,y,yerr=e,color=c,linestyle='none',marker=m,mfc='white',capsize=2,ms=4,mew=1)
    print(branch,mc)
b.set(xlabel=r'Compensated detuning $g-g_*$',ylabel='Wrong-port probability',ylim=(1e-11,.07),xlim=(.002,.12))
b.set_xlabel(r'Detuning from each solution $\delta g$')
b.text(.004,2.1e-6,r'$\propto (\delta g)^2$',color=brick)
b.text(.008,1.8e-10,r'$\propto (\delta g)^4$',color=teal)
b.legend(loc='upper left',handlelength=1.5,borderaxespad=.15)
label(a,'a');label(b,'b')
fig.savefig('fold.pdf')
q=np.genfromtxt('data/packets.csv',names=True,delimiter=',')
f=q[(q['x']==0)&(q['n']==40)&(q['d']==13)&(q['rms']>=.0001)]
fig,(a,b)=pair()
for key,m,c,name in [('port','o',brick,'Direction'),('joint','s',teal,'Full packet')]:
    a.loglog(f['rms'],f[key],'-'+m,c=c,label=name,lw=1.3,ms=4,mfc='white',mew=1)
    for r in q[(q['d']==15)|(q['n']==72)]:
        ref=f[f['rms']==r['rms']][key][0]
        print(key,r['rms'],r['d'],r['n'],r[key]-ref,r[key]/ref-1)
a.text(.00028,2.3e-7,r'$\propto\sigma^2$',color=brick)
a.text(.0011,4e-11,r'$\propto\sigma^4$',color=teal)
a.legend(loc='upper left',borderaxespad=.17)
a.set(xlabel=r'Rms energy width $\sigma$',ylabel='Discrimination error',ylim=(9e-14,.21))
a.yaxis.set_major_locator(FixedLocator([1e-13,1e-10,1e-7,1e-4,1e-1]))
for s,c,m,lab in [(1e-3,brick,'s',r'$10^{-3}$'),(1e-4,gold,'^',r'$10^{-4}$'),(1e-5,blue,'o',r'$10^{-5}$'),(0,teal,'D','$0$')]:
    r=q[(q['x']>0)&(q['rms']==s)]
    b.loglog(r['x'],r['port'],'-'+m,c=c,lw=1.15,label=lab,ms=3.3,mfc='white',mew=.9)
b.set(xlabel=r'Compensated detuning $g-g_*$',ylabel='Wrong-port probability',ylim=(1e-11,5e-4))
b.legend(ncol=2,loc='lower right',columnspacing=.7,handlelength=1.4,handletextpad=.35,borderaxespad=.3,title=r'Width $\sigma$',title_fontsize=8)
label(a,'a');label(b,'b')
fig.savefig('packet_e0.pdf')
fixed=np.genfromtxt('fixed_delay.csv',delimiter=',',names=True)
delay=np.genfromtxt('delay.csv',delimiter=',',names=True)
band=np.genfromtxt('branch_packet.csv',delimiter=',',names=True)
assert len(fixed)==26 and len(delay)==64 and len(band)==32
print('largest depth difference in d1',max(abs(delay['d1'][:32]-delay['d1'][32:])))
print('largest abs derivative change',max(delay['derivative_change']))
delay=delay[delay['depth']==13]
for data,keys in [(delay,['d1','A','B']),(fixed,['d1','direct','joint']),(band,['direct','joint'])]:
    for k in keys:print('smallest',k,data[np.argmin(data[k])])
fig,ax=plt.subplots(1,3,figsize=(7.04,2.25))
fig.subplots_adjust(left=.075,right=.978,bottom=.205,top=.90,wspace=.40)
for a,lab in zip(ax,'abc'):
    a.grid(axis='y',lw=.45,color='#dbe0e6')
    a.set_axisbelow(True)
    a.text(-.18,1.036,'('+lab+')',transform=a.transAxes,weight='bold',color=navy)
for j,c in enumerate([teal,brick]):
    r=fixed[fixed['branch']==j]
    t=delay[delay['branch']==j]
    for a,X,Y,x,y in [(ax[0],r['E'],r['g'],-.55965455,1.63947221),(ax[1],r['E'],r['d1'],-.55965455,14.89138),(ax[2],t['J'],t['d1'],.93063414,10.470)]:
        a.plot(np.r_[X,x],np.r_[Y,y],'-o',color=c,lw=1.1,ms=2.5)
        if j: a.plot(x,y,'D',color=navy,ms=4.1)
for a in ax[:2]:a.set(xlim=(-.592,.03),xticks=[-.55,-.30,0],xlabel='Incident energy $E$')
ax[0].set(ylabel='Coupling $g$',ylim=(1.14,2.13))
ax[0].text(-.28,1.65,'$J=0.75$',color=navy,ha='center',va='center')
ax[1].set(ylabel=r'$|\Delta\tau_+|/2$',ylim=(9,20))
ax[2].set(xlabel='Target hopping $J$',xlim=(.744,.94),xticks=[.75,.81,.87,.93],ylim=(9,20),ylabel=r'$|\Delta\tau_+|/2$')
ax[2].text(.886,17.4,'$E=0$',ha='center',color=navy)
fig.savefig('delay.pdf')
