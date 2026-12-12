import sys;exec(open('revision/new_analyses.py').read().split('# 2. split')[0].split('diT,diR')[0])
for lam in [(0.7,0.15,0.05,0.1),(0.7,0.15,0.05,0.0),(0.7,0.0,0.05,0.1),(1,0,0,0)]:
    d=D.DSF(R['pass0'][0],True,'composite',lam=lam);order=np.random.default_rng(1).permutation(100);picks={}
    for k in order:
        sc=Sp['pass0'][k];i,p=d.decide(sc);d.observe(i,p,R['pass0'][0]);picks[sc['id']]=i
    c=np.mean([picks[s['id']]==s['truth'] for s in Sp['mean4']])*100
    print(lam,round(c))
