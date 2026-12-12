import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'analysis'); import greenai_study as G
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.spines.top':False,'axes.spines.right':False})
BLUE='#1f4e9c'; GREY='#888888'; LIGHT='#9bb3e0'
runs,rows=G.load_runs('rep/mean4/results.jsonl')
fid,_=G.tool_fidelity(runs,rows)
tools=['CodeCarbon','CarbonTracker','ML CO2 Impact','Green Algorithms','Eco2AI']
st={'inference (GPU)':('o',BLUE,-0.22),'inference (CPU)':('s',GREY,0),'training (GPU)':('^',LIGHT,0.22)}
fig,ax=plt.subplots(figsize=(3.45,2.3))
for ph,(m,c,dy) in st.items():
    d=fid[fid.phase==ph].set_index('tool').loc[tools]; y=np.arange(len(tools))+dy
    ax.errorbar(d.median_ratio,y,xerr=[d.median_ratio-d.min_ratio,d.max_ratio-d.median_ratio],fmt=m,color=c,ms=4,capsize=2,lw=0.9,label=ph)
ax.axvline(1,ls='--',color='k',lw=0.8); ax.set_xscale('log'); ax.set_xticks([0.5,1,2,4]); ax.set_xticklabels(['0.5','1','2','4']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks(range(len(tools))); ax.set_yticklabels([t.replace('CO2','CO$_2$') for t in tools]); ax.invert_yaxis(); ax.set_xlim(0.5,5.2)
ax.set_xlabel('Tool estimate ÷ reference energy (log scale)')
ax.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(0.42,1.2),fontsize=6.5,handletextpad=0.2,columnspacing=0.8)
fig.tight_layout(pad=0.3); fig.savefig('figs/Fig2_col.png',dpi=600); plt.close()
cfgT,_=G.config_findings(runs)
fig,axs=plt.subplots(2,1,figsize=(3.45,4.6))
for ax,(t,title) in zip(axs,[('img','CIFAR-10'),('txt','AG News')]):
    d=cfgT[cfgT.task==t]
    for hw,m,c in [('gpu','o',BLUE),('cpu','s',GREY)]:
        x=d[d.config.str.contains('|'+hw+'|',regex=False)]; ax.scatter(x.latency_ms,x.mWh_per_inf,marker=m,color=c,s=10,label=hw.upper())
    p=d[d.pareto]; ax.scatter(p.latency_ms,p.mWh_per_inf,s=55,facecolors='none',edgecolors='k',lw=1.0,label='Pareto-optimal*')
    for i,(_,r) in enumerate(p.iterrows()):
        lab=r.config.replace('|prune30',' pruned').replace('|none','').replace('|',' ')
        ax.annotate(lab,(r.latency_ms,r.mWh_per_inf),xytext=(6,(-1)**i*6),textcoords='offset points',fontsize=6.5)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(title,fontsize=7.5,pad=2); ax.set_ylabel('Energy per inference (mWh)')
axs[1].set_xlabel('Latency per batch (ms)'); axs[0].legend(frameon=False,fontsize=6.5,loc='lower right')
fig.text(0.01,0.005,'*Among configurations within 2 accuracy points of the best for the task.',fontsize=6)
fig.tight_layout(rect=(0,0.02,1,1),pad=0.3,h_pad=0.6); fig.savefig('figs/Fig4_col.png',dpi=600); plt.close()
