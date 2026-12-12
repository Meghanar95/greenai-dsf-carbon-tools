import sys, copy, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'analysis'); import greenai_study as G
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
BLUE='#1f4e9c'; GREY='#888888'; LIGHT='#9bb3e0'
P=['pass0','pass1','pass2','pass3','mean4']
R={p:G.load_runs(f'rep/{p}/results.jsonl') for p in P}
runs,rows=R['mean4']
# Fig 2
fid,_=G.tool_fidelity(runs,rows)
tools=['CodeCarbon','CarbonTracker','ML CO2 Impact','Green Algorithms','Eco2AI']
st={'inference (GPU)':('o',BLUE,-0.22),'inference (CPU)':('s',GREY,0),'training (GPU)':('^',LIGHT,0.22)}
fig,ax=plt.subplots(figsize=(7.5,3.8))
for ph,(m,c,dy) in st.items():
    d=fid[fid.phase==ph].set_index('tool').loc[tools]; y=np.arange(len(tools))+dy
    ax.errorbar(d.median_ratio,y,xerr=[d.median_ratio-d.min_ratio,d.max_ratio-d.median_ratio],fmt=m,color=c,ms=7,capsize=3,label=ph)
ax.axvline(1,ls='--',color='k',lw=1); ax.set_xscale('log'); ax.set_xticks([0.5,1,2,4]); ax.set_xticklabels(['0.5','1','2','4']); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks(range(len(tools))); ax.set_yticklabels([t.replace('CO2','CO$_2$') for t in tools]); ax.invert_yaxis(); ax.set_xlim(0.5,5.2)
ax.set_xlabel('Tool estimate ÷ reference energy (median, min–max; log scale)')
ax.legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(0.5,1.15))
fig.tight_layout(); fig.savefig('figs/Fig2_tool_ratio.png',dpi=300); plt.close()
# Fig 3 with range across 4 passes
S0=G.make_scenarios(R['pass0'][0],100)
def rescore(r):
    out=[]
    for s in S0:
        s=copy.deepcopy(s); met=G.scenario_metrics(r,s); ok=G.feasible(r,met,s); Om=G.omega(met,ok,s['w']); s['truth']=int(np.where(ok)[0][np.argmin(Om[ok])]); out.append(s)
    return out
bl={p:G.baselines(R[p][0],rescore(R[p][0]),'data/scenario_results.csv')[0] for p in P}
B=bl['mean4']; lo=pd.concat([bl[p].correct for p in P[:4]],axis=1).min(axis=1); hi=pd.concat([bl[p].correct for p in P[:4]],axis=1).max(axis=1)
name={'Measured multi-objective selection (oracle)':'Measured balanced selection','GreenAI-DSF (original run)':'GreenAI-DSF (predict + feedback)','GreenAI-DSF (no feedback) (original run)':'GreenAI-DSF (predict only)','Lowest energy, accuracy only (original baseline)':'Lowest energy, accuracy only (tool baseline)'}
off={'Measured multi-objective selection (oracle)':(9,0,'left'),'GreenAI-DSF (original run)':(9,0,'left'),'Lowest cost, all constraints':(10,9,'left'),'Lowest energy, all constraints':(10,-1,'left'),'Rule of thumb (no measurement)':(10,-10,'left'),'Lowest energy, accuracy only (original baseline)':(-4,-15,'left'),'GreenAI-DSF (no feedback) (original run)':(8,13,'left'),'Lowest latency, all constraints':(0,-24,'center'),'Random feasible':(9,-12,'left'),'Highest accuracy, all constraints':(9,0,'left')}
fig,ax=plt.subplots(figsize=(7.5,4.0))
for m,r in B.iterrows():
    c=BLUE if ('DSF' in m or 'oracle' in m) else GREY
    ax.errorbar(r.E,r.correct,yerr=[[r.correct-lo[m]],[hi[m]-r.correct]],fmt='o',color=c,ms=7,capsize=3)
    dx,dy,ha=off[m]; ax.annotate(name.get(m,m),(r.E,r.correct),xytext=(dx,dy),textcoords='offset points',fontsize=8,ha=ha,va='center')
ax.set_xscale('log'); ax.set_xticks([100,200,500,1000,2000]); ax.set_xticklabels(['100','200','500','1000','2000']); ax.set_xlim(100,4200); ax.set_ylim(-5,105)
ax.set_xlabel('Mean 12-month energy of the chosen configuration (Wh, log scale)'); ax.set_ylabel('Matches balanced decision (%)')
fig.tight_layout(); fig.savefig('figs/Fig3_policies_old.png',dpi=300); plt.close()
# Fig 4
cfgT,_=G.config_findings(runs)
fig,axs=plt.subplots(1,2,figsize=(8,3.9))
for ax,(t,title) in zip(axs,[('img','CIFAR-10'),('txt','AG News')]):
    d=cfgT[cfgT.task==t]
    for hw,m,c in [('gpu','o',BLUE),('cpu','s',GREY)]:
        x=d[d.config.str.contains('|'+hw+'|',regex=False)]; ax.scatter(x.latency_ms,x.mWh_per_inf,marker=m,color=c,s=22,label=hw.upper())
    p=d[d.pareto]; ax.scatter(p.latency_ms,p.mWh_per_inf,s=110,facecolors='none',edgecolors='k',lw=1.3,label='Pareto-optimal*')
    for i,(_,r) in enumerate(p.iterrows()):
        lab=r.config.replace('|prune30',' pruned').replace('|none','').replace('|',' ')
        ax.annotate(lab,(r.latency_ms,r.mWh_per_inf),xytext=(7,(-1)**i*7),textcoords='offset points',fontsize=7.5)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_title(title); ax.set_xlabel('Latency per batch (ms)')
axs[0].set_ylabel('Energy per inference (mWh)'); axs[0].legend(frameon=False,fontsize=8,loc='lower right')
fig.text(0.01,0.01,'*Among configurations within 2 accuracy points of the best for the task.',fontsize=7.5)
fig.tight_layout(rect=(0,0.04,1,1)); fig.savefig('figs/Fig4_energy_latency.png',dpi=300); plt.close()
print(p[['config']].values.ravel()); print(cfgT[cfgT.pareto].config.tolist())
