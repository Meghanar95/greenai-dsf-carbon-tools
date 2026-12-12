import sys, copy, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0,'analysis'); import greenai_study as G
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
BLUE='#1f4e9c'; GREY='#888888'
P=['pass0','pass1','pass2','pass3','mean4']
R={p:G.load_runs(f'rep/{p}/results.jsonl') for p in P}
S0=G.make_scenarios(R['pass0'][0],100)
def rescore(r):
    out=[]
    for s in S0:
        s=copy.deepcopy(s); met=G.scenario_metrics(r,s); ok=G.feasible(r,met,s); Om=G.omega(met,ok,s['w']); s['truth']=int(np.where(ok)[0][np.argmin(Om[ok])]); out.append(s)
    return out
bl={p:G.baselines(R[p][0],rescore(R[p][0]),'data/scenario_results.csv')[0] for p in P}
B=bl['mean4'].copy(); lo=pd.concat([bl[p].correct for p in P[:4]],axis=1).min(axis=1); hi=pd.concat([bl[p].correct for p in P[:4]],axis=1).max(axis=1)
# same-objective prediction variant with feedback (revision/pred_pass0fb.py)
B.loc['SAME','correct']=27; B.loc['SAME','E']=573.4; lo['SAME']=24; hi['SAME']=29
name={'Measured multi-objective selection (oracle)':'Measured balanced selection','GreenAI-DSF (original run)':'Prediction, composite + feedback','GreenAI-DSF (no feedback) (original run)':'Prediction, composite only','Lowest energy, accuracy only (original baseline)':'Lowest energy, accuracy only (tool baseline)','SAME':'Prediction, balanced objective + feedback'}
off={'Measured multi-objective selection (oracle)':(9,0,'left'),'GreenAI-DSF (original run)':(9,0,'left'),'Lowest cost, all constraints':(10,9,'left'),'Lowest energy, all constraints':(10,-1,'left'),'Rule of thumb (no measurement)':(10,-10,'left'),'Lowest energy, accuracy only (original baseline)':(-4,-15,'left'),'GreenAI-DSF (no feedback) (original run)':(8,13,'left'),'Lowest latency, all constraints':(0,-24,'center'),'Random feasible':(9,-12,'left'),'Highest accuracy, all constraints':(9,0,'left'),'SAME':(9,6,'left')}
fig,ax=plt.subplots(figsize=(7.5,4.0))
for m,r in B.iterrows():
    c=BLUE if ('DSF' in m or 'oracle' in m or m=='SAME') else GREY
    mk='D' if m=='SAME' else 'o'
    ax.errorbar(r.E,r.correct,yerr=[[r.correct-lo[m]],[hi[m]-r.correct]],fmt=mk,color=c,ms=7 if mk=='o' else 6,capsize=3)
    dx,dy,ha=off[m]; ax.annotate(name.get(m,m),(r.E,r.correct),xytext=(dx,dy),textcoords='offset points',fontsize=8,ha=ha,va='center')
ax.set_xscale('log'); ax.set_xticks([100,200,500,1000,2000]); ax.set_xticklabels(['100','200','500','1000','2000']); ax.set_xlim(100,4200); ax.set_ylim(-5,105)
ax.set_xlabel('Mean 12-month energy of the chosen configuration (Wh, log scale)'); ax.set_ylabel('Matches balanced decision (%)')
fig.tight_layout(); fig.savefig('figs/Fig3_policies.png',dpi=300); plt.close()
print(B[['correct','E']].round(1).to_string())
