import sys;sys.path.insert(0,'revision');sys.path.insert(0,'analysis')
import greenai_study as G, dsf_port as D, pandas as pd
runs,_=G.load_runs('rep/pass0/results.jsonl'); S=G.make_scenarios(runs,100)
sr=pd.read_csv('data/scenario_results.csv')
for lab,fb in [('GreenAI-DSF',True),('GreenAI-DSF (no feedback)',False)]:
    picks,_=D.run(runs,runs,S,fb,'composite'); o=sr[sr.method==lab].set_index('scen').config
    print(lab,'match original picks:',sum(runs.config[picks[k]]==o[k] for k in o.index),'/',len(o))
