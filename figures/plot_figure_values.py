"""Generate manuscript Figs. 4, 6, 7 from the exact published-table CSV values."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import MaxNLocator
import sys
HERE=Path(__file__).resolve().parent
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else HERE
OUT.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7.3,'ytick.labelsize':7.3,'legend.fontsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':450})
def rows(n):
 with open(HERE/n,encoding='utf-8-sig',newline='') as f:return list(csv.reader(f))[1:]
def save(fig,n):
 for ext in ['png','pdf']:fig.savefig(OUT/f'Fig_{n}.{ext}',dpi=450,facecolor='white')
 plt.close(fig)
pol=['GRASP','Pallas-M','SoftHO-M']
colors=['#2871A7','#D78022','#519270']
hatch=['','//','..']
G=rows('gpu_figure_values.csv')
profiles=list(dict.fromkeys(r[0] for r in G))
labels=['Fast','Nom.','Uniform','PF 2.5×','PF 6.5×','Mixed']
fig,axs=plt.subplots(3,2,figsize=(6.15,6.35))
fig.subplots_adjust(left=.10,right=.98,bottom=.105,top=.96,hspace=.92,wspace=.31)
spec=[(2,'Response (s)'),(3,'Stall (s)'),(4,'Arrival TPOT (ms)'),(5,'Slow iterations (%)'),(6,'Completion (%)')]
for ax,(col,title),letter in zip(axs.ravel(),spec,'abcde'):
 for j,p in enumerate(pol):
  v=[float(next(r[col] for r in G if r[0]==g and r[1]==p)) for g in profiles]
  ax.bar(np.arange(6)+(j-1)*.25,v,.24,color=colors[j],edgecolor='#333333',linewidth=.35,hatch=hatch[j],label=p,zorder=3)
 ax.set_ylabel(title); ax.text(.5,-.43,f'({letter})',transform=ax.transAxes,ha='center',va='top',fontsize=9)
 ax.set_xticks(range(6),labels,rotation=25,ha='right')
 ax.set_ylim(bottom=0);ax.yaxis.set_major_locator(MaxNLocator(4));ax.grid(axis='y',alpha=.3,zorder=0)
 if col==4:ax.axhline(49.98,color='#AE3131',ls='--',lw=1)
 if col in [5,6]:ax.set_ylim(0,105)
axs[2,1].axis('off')
handles,labels_legend=axs[0,0].get_legend_handles_labels()
axs[2,1].legend(handles,labels_legend,loc='center',frameon=False,ncol=1)
save(fig,4)

F=rows('forwarding_figure_values.csv')
row_keys=list(dict.fromkeys((r[0],r[1]) for r in F))
fig,axs=plt.subplots(3,2,figsize=(6.15,7.45))
fig.subplots_adjust(left=.19,right=.98,bottom=.095,top=.97,hspace=.56,wspace=.23)
spec=[(3,'Response (s)',2),(4,'Stall (s)',3),(5,'Arrival TPOT (ms)',2),(6,'Completion (%)',1),(7,'Forwarding (GB)',3),(8,'Total traffic (GB)',1)]
for ax,(col,title,dec),letter in zip(axs.ravel(),spec,'abcdef'):
 a=np.array([[float(next(r[col] for r in F if (r[0],r[1])==k and r[2]==p)) for p in pol] for k in row_keys])
 im=ax.imshow(a,cmap='Blues',aspect='auto',vmin=0,vmax=(100 if col==6 else max(a.max(),.001)))
 ax.text(.5,-.15,f'({letter})',transform=ax.transAxes,ha='center',va='top',fontsize=9)
 ax.set_xticks(range(3),['GRASP','Pallas-M','SoftHO-M'],fontsize=7)
 ax.tick_params(length=0,pad=2)
 ax.set_yticks(range(9),[f'{k[0]} {k[1]}' for k in row_keys] if ax in axs[:,0] else ['']*9)
 for y in range(9):
  for x in range(3):
   val=a[y,x]
   ax.text(x,y,f'{val:.{dec}f}',ha='center',va='center',fontsize=7.1,color='white' if im.norm(val)>.65 else '#102331')
 for y in [2.5,5.5]:ax.axhline(y,color='white',linewidth=2)
 for spl in ax.spines.values():spl.set_visible(False)
save(fig,6)

A=rows('ablation_figure_values.csv')
names=[r[0] for r in A]
names=['Soft handover','Route prediction','Lookahead','SLO guard','Adaptive draft','Switching rule','Weighted backhaul']
a=np.array([[[float(v.strip().replace('−','-')) for v in x.split('/')] for x in r[1:]] for r in A])
fig,axs=plt.subplots(1,3,figsize=(6.15,3.20))
fig.subplots_adjust(left=.235,right=.99,top=.955,bottom=.24,wspace=.18)
for ax,j,title,dec in zip(axs,range(3),['(a) Response (s)','(b) TPOT (ms)','(c) KV traffic (GB)'],[2,1,0]):
 v=a[:,:,j];m=np.max(np.abs(v))
 im=ax.imshow(v,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-m,vcenter=0,vmax=m))
 
 ax.set_xticks(range(3),['Nom.','Heavy','Het.'],fontsize=7)
 ax.set_yticks(range(len(names)),names if j==0 else ['']*len(names));ax.tick_params(length=0,pad=2)
 for y in range(v.shape[0]):
  for x in range(3):
   val=v[y,x];lab=f'{val:+.{dec}f}' if abs(val)>10**(-dec)/2 else f'{0:.{dec}f}'
   ax.text(x,y,lab,ha='center',va='center',fontsize=7,color='white' if abs(val)/m>.68 else '#222222')
 cb=fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.065,pad=.15,ticks=[-m,0,m]);cb.ax.tick_params(labelsize=7,length=2)
 cb.outline.set_linewidth(.4)
 pos=cb.ax.get_position();fig.text((pos.x0+pos.x1)/2,.055,f'({chr(97+j)})',ha='center',va='center',fontsize=9)
 cb.ax.get_xticklabels()[0].set_ha('left');cb.ax.get_xticklabels()[-1].set_ha('right')
 for sp in ax.spines.values():sp.set_visible(False)
save(fig,7)
