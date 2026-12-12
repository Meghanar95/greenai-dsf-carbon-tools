import sys, copy, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0,'analysis'); import greenai_study as G
P=['pass0','pass1','pass2','pass3','mean4']
R={p:G.load_runs(f'rep/{p}/results.jsonl') for p in P}
S0=G.make_scenarios(R['pass0'][0],100)
def rescore(runs):
    out=[]
    for s in S0:
        s=copy.deepcopy(s); met=G.scenario_metrics(runs,s); ok=G.feasible(runs,met,s)
        Om=G.omega(met,ok,s['w']); s['truth']=int(np.where(ok)[0][np.argmin(Om[ok])]); s['n_ok']=int(ok.sum()); out.append(s)
    return out
Sp={p:rescore(R[p][0]) for p in P}
res={}
for p in P:
    runs,rows=R[p]; S=Sp[p]
    fid,rank=G.tool_fidelity(runs,rows)
    diT,diR=G.decision_impact(runs,S); blT,blR=G.baselines(runs,S,'data/scenario_results.csv')
    res[p]=dict(fid=fid,rank=rank,diT=diT,diR=diR,blT=blT,blR=blR,flops=G.flops_proxy(runs),prof=G.profiling_cost(runs,rows),cfg=G.config_findings(runs))
M=res['mean4']; runs=R['mean4'][0]
pd.set_option('display.width',250)
print('### Table3 mean4'); print(M['fid'].round(3).to_string(index=False)); print(M['rank'].round(3).to_string(index=False))
print('### ranges over passes0-3: median ratio')
fr=pd.concat([res[p]['fid'].set_index(['phase','tool']).median_ratio for p in P[:4]],axis=1); print(pd.DataFrame({'min':fr.min(1),'max':fr.max(1)}).round(2).to_string())
rr=pd.concat([res[p]['rank'].set_index('tool').spearman_all for p in P[:4]],axis=1); print('spearman range',rr.min(1).round(3).to_dict(),rr.max(1).round(3).to_dict())
print('within-task min mean4',M['rank'][['spearman_img','spearman_txt']].min().round(3).to_dict())
print('### Table4 mean4'); print(M['diT'].to_string())
d=M['diR']; print((d.groupby(['tool','task']).correct.mean()*100).unstack().round(0))
dr=pd.concat([res[p]['diT'].same_decision for p in P[:4]],axis=1); print('same_decision range',pd.DataFrame({'min':dr.min(1),'max':dr.max(1)}).to_string())
print('regret max mean4',M['diT'].regret.max())
print('### Table5 mean4'); print(M['blT'].round(3).to_string())
br=pd.concat([res[p]['blT'].correct for p in P[:4]],axis=1); print(pd.DataFrame({'min':br.min(1),'max':br.max(1)}).to_string())
B=M['blR']; 
def corr(m): return B[B.method==m].set_index('scen').correct
print('rule by task', (B[B.method.str.startswith('Rule')].groupby('task').correct.mean()*100).to_dict(), 'rule feasible',B[B.method.str.startswith('Rule')].feasible.mean())
print('baseline feasible', B[B.method.str.startswith('Lowest energy, acc')].feasible.mean())
# McNemar
def mcn(a,b):
    a=a.reindex(b.index); n10=int((a&~b).sum()); n01=int((~a&b).sum()); return n10,n01,stats.binomtest(min(n10,n01),n10+n01).pvalue
eco=d[d.tool=='Eco2AI'].set_index('scen').correct
print('McNemar eco vs lowestE',mcn(eco,corr('Lowest energy, all constraints')))
print('McNemar DSF vs lowestE',mcn(corr('GreenAI-DSF (original run)'),corr('Lowest energy, all constraints')))
print('McNemar DSF vs rule',mcn(corr('GreenAI-DSF (original run)'),corr('Rule of thumb (no measurement)')))
def wilson(k,n=100,z=1.96):
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return round(100*(c-h)),round(100*(c+h))
for k in sorted(set([int(x) for x in M['diT'].same_decision]+[int(x) for x in M['blT'].correct])): print('wilson',k,wilson(k))
# DSF learning curve on mean4
sr=pd.read_csv('data/scenario_results.csv'); dsf=sr[sr.method=='GreenAI-DSF'].sort_values('step')
c=corr('GreenAI-DSF (original run)').reindex(dsf.scen.values).values; print('DSF first50 %.0f last50 %.0f'%(100*c[:50].mean(),100*c[50:].mean()))
print('### FLOPs mean4'); f=M['flops']; f['p']=[2*stats.t.sf(abs(r*np.sqrt(8/(1-r*r))),8) for r in f.spearman_flops_vs_energy]; print(f.round(3).to_string(index=False))
print('### profiling mean4'); print(M['prof'].to_string()); print('profiling pass0'); print(res['pass0']['prof'].to_string())
cfgT,q=M['cfg']; print(cfgT.head(3).to_string()); 
# config findings
c=runs.copy(); c['mWh']=c.e_ref*1000
for t in ['img','txt']: x=c[c.task==t].sort_values('mWh').iloc[0]; print('lowest',t,x.config,round(x.mWh,5))
ref=d[d.tool=='reference']; print('FP16 b64 chosen',ref.pick.str.endswith('gpu|fp16|64').sum(),'CPU picks noGPU',ref[~ref.gpu].pick.str.contains('|cpu|',regex=False).sum(),(~ref.gpu).sum(),'CPU picks GPU',ref[ref.gpu].pick.str.contains('|cpu|',regex=False).sum())
b1=c[c.bs==1]; print('min b1 latency',b1.latency_ms.min().round(2),b1.loc[b1.latency_ms.idxmin(),'config'])
w=c.pivot_table(index=['model','comp','hw','prec'],columns='bs',values='e_ref'); print('batch ratio max',(w[1]/w[64]).max().round(1),(w[1]/w[64]).idxmax())
# GPU vs CPU
g=c.pivot_table(index=['model','comp','bs'],columns=['hw'],values='e_ref',aggfunc='min'); print('GPU advantage at b64',(g.cpu/g.gpu).xs(64,level='bs').round(1).to_dict())
acc=c.set_index('config').test_acc
cpu_same=[]
for (m,cp) in [(m,cp) for m in ['MobileNetV3','EfficientNet-B0','ResNet18'] for cp in ['none','prune30']]:
    gp=c[(c.model==m)&(c.comp==cp)&(c.hw=='gpu')&(c.bs==1)].e_ref.min()
    a32=acc[f'{m}|{cp}|cpu|fp32|1']; cands=c[(c.model==m)&(c.comp==cp)&(c.hw=='cpu')&(c.bs==1)]
    cands=cands[cands.test_acc>=a32-0.2]; cpu_same.append(1-cands.e_ref.min()/gp)
print('CPU b1 saving same acc',[round(100*x,1) for x in cpu_same])
tx=g.xs(1,level='bs').loc[['TinyBERT','DistilBERT']]; print('transformer b1 cpu/gpu',(tx.cpu/tx.gpu).round(2).to_dict())
lat=c.pivot_table(index=['model','comp','bs'],columns='hw',values='latency_ms',aggfunc='min'); print('CPU always slower',(lat.cpu>lat.gpu).all(),(lat.cpu/lat.gpu).min().round(2))
i8=c[c.hw=='cpu'].pivot_table(index=['model','comp','bs'],columns='prec',values='e_ref').dropna(subset=['int8']); r=(i8.int8/i8.fp32); print('INT8/FP32',r.round(2).to_dict())
# noise finding
tr=pd.DataFrame({p:[s['truth'] for s in Sp[p]] for p in P})
print('noise: pass k oracle == mean4 oracle',[round((tr[p]==tr['mean4']).mean(),2) for p in P[:4]],'pairwise passes', [round((tr[a]==tr[b]).mean(),2) for i,a in enumerate(P[:4]) for b in P[i+1:4]], 'all four same',tr[P[:4]].nunique(1).eq(1).mean())
# regret of single-pass decision evaluated on mean4
reg=[]
for p in P[:4]:
    rr_=[]
    for s in Sp['mean4']:
        met=G.scenario_metrics(runs,s); ok=G.feasible(runs,met,s); pick=Sp[p][s['id']]['truth']
        rr_.append(np.nan if not ok[pick] else G.omega(met,ok,s['w'])[pick]-G.omega(met,ok,s['w'])[s['truth']])
    reg.append((p,np.mean(~np.isnan(rr_)),np.nanmean(rr_)))
print('single-pass picks on mean4: feasible, mean regret',reg)
print('n_ok<2 in mean4',sum(s['n_ok']<2 for s in Sp['mean4']))
# energy/latency CV
cs=[res[p]['cfg'][0].set_index('config') if 'e_ref' in res[p]['cfg'][0] else None for p in P[:4]]
