"""Packet figure at the fixed-target merger, from data_fixed/packets.csv. Style follows figures.py."""
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
mpl.rcParams.update({'font.size':8.6,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'legend.frameon':False,'legend.fontsize':7.8,'xtick.labelsize':7.8,'ytick.labelsize':7.8,'pdf.fonttype':42,'mathtext.fontset':'dejavusans','axes.labelpad':3,'xtick.major.size':3,'ytick.major.size':3})
navy='#183754'; teal='#007d73'; brick='#b54721'; blue='#4264a5'; gold='#966615'
fig,ax=plt.subplots(1,2,figsize=(7.02,2.56))
fig.subplots_adjust(left=.093,right=.975,bottom=.19,top=.94,wspace=.37)
for a in ax:
    a.grid(axis='y',lw=.45,color='#dbe0e6'); a.set_axisbelow(True)
def label(ax,c):ax.text(-.19,1.02,'('+c+')',transform=ax.transAxes,size=9.3,weight='bold',color=navy)
a,b=ax
q=np.genfromtxt('data_fixed/packets.csv',names=True,delimiter=',')
f=q[(q['x']==0)&(q['n']==40)&(q['d']==13)&(q['rms']>=.0001)]
worst=0
for key,m,c,name in [('port','o',brick,'Direction'),('joint','s',teal,'Full packet')]:
    a.loglog(f['rms'],f[key],'-'+m,c=c,label=name,lw=1.3,ms=4,mfc='white',mew=1)
    for r in q[(q['x']==0)&((q['d']==15)|(q['n']==72))]:
        ref=f[f['rms']==r['rms']][key][0]
        worst=max(worst,abs(r[key]-ref))
        print(key,r['rms'],r['d'],r['n'],r[key]-ref,r[key]/ref-1)
print('largest absolute change',worst)
a.text(.00028,4.5e-7,r'$\propto\sigma^2$',color=brick)
a.text(.0011,1.5e-10,r'$\propto\sigma^4$',color=teal)
a.legend(loc='upper left',borderaxespad=.17)
a.set(xlabel=r'Rms energy width $\sigma$',ylabel='Discrimination error',ylim=(9e-14,.5))
a.yaxis.set_major_locator(FixedLocator([1e-13,1e-10,1e-7,1e-4,1e-1]))
for s,c,m,lab in [(1e-3,brick,'s',r'$10^{-3}$'),(1e-4,gold,'^',r'$10^{-4}$'),(1e-5,blue,'o',r'$10^{-5}$'),(0,teal,'D','$0$')]:
    r=q[(q['x']>0)&(q['rms']==s)]
    b.loglog(r['x'],r['port'],'-'+m,c=c,lw=1.15,label=lab,ms=3.3,mfc='white',mew=.9)
    if s==0:print('quartic check p/x^4',(r['port']/r['x']**4).tolist())
b.set(xlabel=r'Compensated detuning $g-g_f$',ylabel='Wrong-port probability',ylim=(1e-11,1e-3))
b.legend(ncol=2,loc='lower right',columnspacing=.7,handlelength=1.4,handletextpad=.35,borderaxespad=.3,title=r'Width $\sigma$',title_fontsize=8)
label(a,'a');label(b,'b')
fig.savefig('packet_fixed.pdf')
r=q[(q['x']==0)&(q['n']==40)&(q['d']==13)&(q['rms']==.01)][0]
print('sigma=.01 T1 R2 port joint arms resolved',r['T1'],r['R2'],r['port'],r['joint'],r['arms'],r['resolved'])
print('max residual',q['maxResidual'].max())
