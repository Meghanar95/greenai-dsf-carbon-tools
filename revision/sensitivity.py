import sys,copy,numpy as np,pandas as pd
sys.path.insert(0,'analysis');sys.path.insert(0,'revision')
import greenai_study as G, dsf_port as D
R={p:G.load_runs(f'rep/{p}/results.jsonl')[0] for p in ['pass0','mean4']}
runs=R['mean4']
def gen(runs,n=100,seed=7,p_gpu=0.6,B=(20,600),alpha=1.0,amin=(1,8),vol=(4.0,6.5)):
    rng=np.random.default_rng(seed);S=[];tries=0
    while len(S)<n and tries<20000:
        tries+=1;task='img' if len(S)%2==0 else 'txt';sub=runs[runs.task==task]
        s=dict(task=task,gpu=bool(rng.random()<p_gpu),volume=float(10**rng.uniform(*vol)),B=float(rng.uniform(*B)),
          A_min=float(sub.test_acc.max()-rng.uniform(*amin)),T=float(rng.choice([20,100,500,2000])),M=float(rng.choice([2,4,8,16])),
          pref=str(rng.choice(['cloud','edge'])),w=list(rng.dirichlet(np.ones(5)*alpha)),readiness=list(rng.uniform(0.2,1.0,4)))
        met=G.scenario_metrics(runs,s);ok=G.feasible(runs,met,s)
        if ok.sum()>=2:
            s['id']=len(S);s['ok']=ok;s['truth']=int(np.where(ok)[0][np.argmin(G.omega(met,ok,s['w'])[ok])]);S.append(s)
    return S
def summarize(S):
    diT,diR=G.decision_impact(runs,S)
    tool=(diR.groupby('tool').correct.mean()*100)
    blT,blR=G.baselines(runs,S)
    sing=blR[blR.method.str.contains('all constraints')].groupby('method').correct.mean()*100
    return dict(n_gpu=sum(s['gpu'] for s in S),tool_min=tool.min(),tool_max=tool.max(),tool_min_name=tool.idxmin(),single_max=sing.max(),single_min=sing.min(),lowE=sing.get('Lowest energy, all constraints'))
V={'main distributions, seed 7 (scenarios from mean)':{},
   **{f'seed {k}':dict(seed=k) for k in [11,23,42,101,2026]},
   'GPU probability 0.3':dict(p_gpu=0.3),'GPU probability 0.9':dict(p_gpu=0.9),
   'budget USD 20-200':dict(B=(20,200)),'budget USD 100-2000':dict(B=(100,2000)),
   'accuracy margin 0.5-3 points':dict(amin=(0.5,3)),'accuracy margin 3-15 points':dict(amin=(3,15)),
   'volume 10^3-10^5':dict(vol=(3.0,5.0)),'volume 10^5-10^7':dict(vol=(5.0,7.0)),
   'extreme weights (Dirichlet 0.3)':dict(alpha=0.3),'near-equal weights (Dirichlet 5)':dict(alpha=5.0)}
rows=[]
for k,v in V.items():
    S=gen(runs,**v);r=summarize(S);r['variant']=k;rows.append(r);print(k,{a:(round(b,1) if isinstance(b,float) else b) for a,b in r.items()},flush=True)
pd.DataFrame(rows).to_csv('revision/sensitivity_scenarios.csv',index=False)
# lambda sensitivity of the composite (original pass-0 scenarios, feedback from pass 0, evaluated on mean4)
exec(open('revision/new_analyses.py').read().split('# 2. split')[0].split('diT,diR')[0].split("P=['pass0'")[0])
