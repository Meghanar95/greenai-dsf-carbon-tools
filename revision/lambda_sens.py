import sys;exec(open('revision/new_analyses.py').read().split('# 2. split')[0].split('diT,diR')[0])
res=[]
for l2 in [0,0.05,0.1,0.15,0.2,0.3,0.4]:
  for l4 in [0,0.1,0.2]:
    l1=1-l2-l4-0.05
    d=D.DSF(R['pass0'][0],True,'composite',lam=(l1,l2,0.05,l4));order=np.random.default_rng(1).permutation(100);picks={}
    for k in order:
        sc=Sp['pass0'][k];i,p=d.decide(sc);d.observe(i,p,R['pass0'][0]);picks[sc['id']]=i
    c=np.mean([picks[s['id']]==s['truth'] for s in Sp['mean4']])*100;res.append((l1,l2,l4,c))
import pandas as pd;df=pd.DataFrame(res,columns=['l1','srs','fb','agree']);print(df.pivot(index='srs',columns='fb',values='agree').to_string())
# order sensitivity
cs=[]
for seed in [1,2,3,4,5]:
    d=D.DSF(R['pass0'][0],True,'composite');order=np.random.default_rng(seed).permutation(100);picks={}
    for k in order:
        sc=Sp['pass0'][k];i,p=d.decide(sc);d.observe(i,p,R['pass0'][0]);picks[sc['id']]=i
    cs.append(np.mean([picks[s['id']]==s['truth'] for s in Sp['mean4']])*100)
print('order seeds',cs)
