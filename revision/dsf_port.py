"""Port of the notebook's GreenAI-DSF prediction variant (cell 20/22), plus a same-objective variant."""
import sys, numpy as np, pandas as pd
sys.path.insert(0,'analysis'); import greenai_study as G
CFG=G.CFG
HWSPEC={'gpu':dict(peak={'fp32':8.1e12,'fp16':65e12},power=70.0),'cpu':dict(peak={'fp32':1.0e11,'int8':4.0e11},power=24.0)}
def met_pred(df,s,e,L,M):
    d=df.copy(); d['e_p']=e.values; d['latency_ms']=L.values; d['mem_gb']=M.values; d['test_acc']=df.val_acc.values
    return G.scenario_metrics(d,s,'e_p','train_ref')
class DSF:
    def __init__(s,df,feedback=True,objective='composite',kappa=0.5,lam=(0.7,0.15,0.05,0.1)):
        s.df=df.reset_index(drop=True);s.feedback=feedback;s.obj=objective;s.kappa=kappa;s.lam=lam;s.w_={};s.kb={};s.fb={}
    def predict(s):
        df=s.df;P=pd.DataFrame(index=df.index)
        peak=np.array([HWSPEC[h]['peak'][p] for h,p in zip(df.hw,df.prec)])
        T=df.bs*df.flops/(peak*np.where(df.hw=='gpu',0.25,0.3))*1000
        corr=np.array([s.w_.get(g,1.0) for g in zip(df.hw,df.prec,df.bs)])
        P['L']=T*corr
        bpp=df.prec.map({'fp32':4,'fp16':2,'int8':1})
        P['M']=(df.params*bpp+df.bs*df.flops*2e-4)/1e9
        Pw=np.array([HWSPEC[h]['power'] for h in df.hw]); U=np.where(df.hw=='gpu',0.6,1.0)
        P['e']=Pw*U*(P.L/1000)/df.bs/3600
        for i,c in enumerate(df.config):
            if c in s.kb: P.loc[i,['L','e','M']]=s.kb[c]
        return P
    def decide(s,sc):
        df=s.df;P=s.predict();met=met_pred(df,sc,P.e,P.L,P.M)
        ok=G.feasible(df,met,sc)
        if not ok.any(): ok=((df.task==sc['task'])&((df.hw=='cpu')|sc['gpu'])).values
        w=sc['w']
        if s.obj=='same':
            Om=G.omega(met,ok,w); i=int(np.argmin(np.where(ok,Om,np.inf))); return i,P.loc[i]
        nrm=G.nrm
        A_n,E_e,C_e=nrm(met.A,ok),1-nrm(met.E,ok),1-nrm(met.CO2,ok); L_n=nrm(met.L,ok)
        Psi=w[4]*A_n+w[0]*E_e+w[1]*C_e-w[2]*nrm(met.cost,ok)-w[3]*L_n
        U_r=1-nrm(met.mem,ok)
        SRS=(w[4]*A_n+w[0]*E_e+w[1]*C_e+w[2]*U_r)/(w[4]+w[0]+w[1]+w[2])
        GRI=float(np.mean(sc['readiness'])); F_b=np.array([s.fb.get(c,1.0) for c in df.config])
        l1,l2,l3,l4=s.lam
        i=int(np.argmax(np.where(ok,l1*nrm(Psi,ok)+l2*SRS+l3*GRI+l4*F_b,-np.inf))); return i,P.loc[i]
    def observe(s,i,pred,runs_obs):
        if not s.feedback: return
        r=runs_obs.loc[i]; obs=dict(L=r.latency_ms,e=r.e_ref,M=r.mem_gb,A=r.test_acc)
        prd=dict(L=pred.L,e=pred.e,M=pred.M,A=r.val_acc)
        s.fb[r.config]=float(np.clip(1-sum(abs((obs[k]-prd[k])/(abs(prd[k])+1e-12)) for k in obs)/4,0,1))
        g=(r.hw,r.prec,r.bs); wo=s.w_.get(g,1.0); base=pred.L/wo
        s.w_[g]=max(1e-3,wo+s.kappa*(obs['L']-pred.L)/base); s.kb[r.config]=[obs['L'],obs['e'],obs['M']]
def run(df_pred,runs_obs,S,feedback,objective):
    d=DSF(df_pred,feedback,objective); order=np.random.default_rng(1).permutation(len(S)); picks={}
    for k in order:
        sc=S[k]; i,p=d.decide(sc); d.observe(i,p,runs_obs); picks[sc['id']]=i
    return picks,order
