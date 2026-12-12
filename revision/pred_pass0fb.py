import sys;exec(open('revision/new_analyses.py').read().split('# 2. split')[0].split('diT,diR')[0])
def evalp(picks,runs_,Ss):
    c=[];f=[];rg=[];E=[];L=[];A=[]
    for s in Ss:
        i=picks[s['id']];met=G.scenario_metrics(runs_,s);ok=s['ok'];Om=G.omega(met,ok,s['w'])
        c.append(i==s['truth']);f.append(bool(ok[i]));E.append(met.E[i]);L.append(met.L[i]);A.append(met.A[i])
        if ok[i]: rg.append(Om[i]-Om[s['truth']])
    return np.array(c),np.mean(f)*100,np.mean(rg),np.mean(E),np.mean(L),np.mean(A)
for obj in ['composite','same']:
  for fb in [True,False]:
    picks,order=D.run(R['pass0'][0],R['pass0'][0],Sp['pass0'],fb,obj)
    r=[evalp(picks,R[p][0],Sp[p]) for p in P]
    c=r[-1][0]; cs=np.array([c[k] for k in order])
    print(obj,fb,'mean4 correct %.0f feas %.0f regret %.3f E %.1f L %.1f A %.2f'%((c.mean()*100,)+r[-1][1:]),'first50 %.0f last50 %.0f'%(100*cs[:50].mean(),100*cs[50:].mean()),'range',[round(x[0].mean()*100) for x in r[:4]])
    if obj=='same' and fb: same_fb=c
    if obj=='composite' and fb: comp_fb=c
from scipy import stats
def mcn(a,b): n10=int((a&~b).sum());n01=int((~a&b).sum());return n10,n01,stats.binomtest(min(n10,n01),n10+n01).pvalue
print(mcn(same_fb,comp_fb))
