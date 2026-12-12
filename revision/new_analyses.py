import sys,copy,numpy as np,pandas as pd
sys.path.insert(0,'analysis');sys.path.insert(0,'revision')
import greenai_study as G, dsf_port as D
from scipy import stats
P=['pass0','pass1','pass2','pass3','mean4']
R={p:G.load_runs(f'rep/{p}/results.jsonl') for p in P}
# 1. scenario generation count
rng=np.random.default_rng(7); runs0=R['pass0'][0]
S0=[];tries=0;gen_gpu=0;rej_gpu=0;rej_cpu=0
while len(S0)<100 and tries<5000:
    tries+=1; task='img' if len(S0)%2==0 else 'txt'; sub=runs0[runs0.task==task]
    s=dict(task=task,gpu=bool(rng.random()<0.6),volume=float(10**rng.uniform(4.0,6.5)),B=float(rng.uniform(20,600)),
      A_min=float(sub.test_acc.max()-rng.uniform(1,8)),T=float(rng.choice([20,100,500,2000])),M=float(rng.choice([2,4,8,16])),
      pref=str(rng.choice(['cloud','edge'])),w=list(rng.dirichlet(np.ones(5))),readiness=list(rng.uniform(0.2,1.0,4)))
    ok=G.feasible(runs0,G.scenario_metrics(runs0,s),s)
    if ok.sum()>=2: s['id']=len(S0);S0.append(s)
    else:
        if s['gpu']: rej_gpu+=1
        else: rej_cpu+=1
print('generated',tries,'kept',len(S0),'rejected gpu',rej_gpu,'rejected cpu-only',rej_cpu)
def rescore(runs):
    out=[]
    for s in S0:
        s=copy.deepcopy(s);met=G.scenario_metrics(runs,s);ok=G.feasible(runs,met,s)
        s['truth']=int(np.where(ok)[0][np.argmin(G.omega(met,ok,s['w'])[ok])]);s['n_ok']=int(ok.sum());s['ok']=ok;out.append(s)
    return out
Sp={p:rescore(R[p][0]) for p in P}
runs=R['mean4'][0];S=Sp['mean4']
diT,diR=G.decision_impact(runs,S)
print('\n## regret 4 dp\n',diT.round(4).to_string())
# 2. split GPU vs CPU-only
print('\n## agreement by hardware availability')
print((diR.groupby(['tool','gpu']).correct.mean()*100).unstack().round(0).to_string())
print('n gpu',sum(s['gpu'] for s in S))
# 3. close calls
hom_hw=[];hom_hwbs=[]
for s in S:
    f=runs[s['ok']]
    if f.hw.nunique()==1: hom_hw.append(s['id'])
    if (f.hw+f.bs.astype(str)).nunique()==1: hom_hwbs.append(s['id'])
for name,ids in [('single platform',hom_hw),('single platform and batch',hom_hwbs)]:
    d=diR[diR.scen.isin(ids)]
    print(f'\n## {name}: n={len(ids)}');print((d.groupby('tool').correct.mean()*100).round(0).to_string())
    print('regret',d.groupby('tool').regret.mean().round(4).to_dict())
# also across passes for single-platform
for name,ids in [('single platform',hom_hw)]:
    rng_=[]
    for p in P[:4]:
        _,dr=G.decision_impact(R[p][0],Sp[p]); rng_.append(dr[dr.scen.isin(ids)].groupby('tool').correct.mean()*100)
    print('range over passes',pd.concat(rng_,axis=1).agg(['min','max'],axis=1).round(0).to_string())
# 4. CO2 merge
diff=0
for s in S:
    met=G.scenario_metrics(runs,s);ok=s['ok'];w=s['w'];w2=[w[0]+w[1],0,w[2],w[3],w[4]]
    a=np.argmin(np.where(ok,G.omega(met,ok,w),np.inf));b=np.argmin(np.where(ok,G.omega(met,ok,w2),np.inf));diff+=a!=b
    assert np.allclose(G.nrm(met.E,ok),G.nrm(met.CO2,ok))
print('\n## CO2 merged: decisions changed',diff)
# 5. GPU-only check vs NVML
g=runs[runs.hw=='gpu']
print('\n## GPU configs vs NVML-only')
print('CodeCarbon GPU term / NVML median',(g.cc_gpu_Wh/g.nvml_gpu_Wh).median().round(3),'min',(g.cc_gpu_Wh/g.nvml_gpu_Wh).min().round(3),'max',(g.cc_gpu_Wh/g.nvml_gpu_Wh).max().round(3))
for t,c in G.TOOLS.items(): print(t,'spearman vs NVML (GPU, per-inference)',round((g[c]/g.n_samples).corr(g.nvml_gpu_Wh/g.n_samples,method='spearman'),3))
print('ref vs NVML spearman',round((g.ref_Wh/g.n_samples).corr(g.nvml_gpu_Wh/g.n_samples,method='spearman'),3),'NVML share of ref median',(g.nvml_gpu_Wh/g.ref_Wh).median().round(3))
c=runs[runs.hw=='cpu']; print('CPU: corr CodeCarbon CPU energy vs run time*?', round((c.cc_cpu_Wh/c.time_s).std()/(c.cc_cpu_Wh/c.time_s).mean(),3),'CV of implied CPU power; median W',round((c.cc_cpu_Wh*3600/c.time_s).median(),2), 'range', round((c.cc_cpu_Wh*3600/c.time_s).min(),2),round((c.cc_cpu_Wh*3600/c.time_s).max(),2))
print('CPU: spearman e_ref vs latency/bs', round(c.e_ref.corr(c.latency_ms/c.bs,method='spearman'),3))
# 6. prediction variant with the same objective
def evalp(picks,runs_,Ss):
    corr=[];feas=[];reg=[];E=[]
    for s in Ss:
        i=picks[s['id']];met=G.scenario_metrics(runs_,s);ok=s['ok'];Om=G.omega(met,ok,s['w'])
        corr.append(i==s['truth']);feas.append(bool(ok[i]));E.append(met.E[i])
        if ok[i]: reg.append(Om[i]-Om[s['truth']])
    return np.array(corr),np.mean(feas)*100,np.mean(reg),np.mean(E)
print('\n## prediction variants (evaluated on mean4; feedback observes the measurements of each pass)')
out={}
for obj in ['composite','same']:
    for fb in [False,True]:
        res=[]
        for p in P:
            picks,order=D.run(R['pass0'][0],R[p][0],Sp[p],fb,obj)
            c,f,rg,E=evalp(picks,R[p][0],Sp[p]); res.append((p,c.mean()*100,f,rg,E))
            if p=='mean4':
                cs=c[[S0.index(S0[k]) for k in order]] if False else np.array([c[k] for k in order])
                out[(obj,fb)]=c
                print(obj,'feedback' if fb else 'no feedback','mean4: correct %.0f feasible %.0f regret %.3f E %.1f | first50 %.0f last50 %.0f'%(c.mean()*100,f,rg,E,100*cs[:50].mean(),100*cs[50:].mean()))
        print('   range over passes0-3:',min(r[1] for r in res[:4]),max(r[1] for r in res[:4]))
def wilson(k,n=100,z=1.96):
    p=k/n;den=1+z*z/n;c=(p+z*z/(2*n))/den;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den;return round(100*(c-h)),round(100*(c+h))
for k in [int(out[('same',True)].sum()),int(out[('same',False)].sum())]: print('wilson',k,wilson(k))
# McNemar same+fb vs composite+fb, and vs lowest energy
blT,blR=G.baselines(runs,S); le=blR[blR.method=='Lowest energy, all constraints'].set_index('scen').correct.reindex(range(100)).values
def mcn(a,b): n10=int((a&~b).sum());n01=int((~a&b).sum());return n10,n01,stats.binomtest(min(n10,n01),n10+n01).pvalue
print('McNemar same+fb vs composite+fb',mcn(out[('same',True)],out[('composite',True)]))
print('McNemar same+fb vs lowest energy',mcn(out[('same',True)],le))
