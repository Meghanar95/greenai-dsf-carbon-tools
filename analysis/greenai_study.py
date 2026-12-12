"""
GreenAI-DSF -- re-analysis for the empirical-study version of the paper (option B).

Runs on a laptop, no GPU: it only reads the measurements the Colab run saved.
Usage:
    python greenai_study.py results.jsonl out_dir

What it does (each step is a function, read them in order):
  1. load_runs()        -> the 80 measured configurations (same as the notebook, cell 16)
  2. make_scenarios()   -> the same 100 enterprise scenarios (notebook cell 18, seed 7)
  3. tool_fidelity()    -> how far each tool's energy estimate is from the measured reference
  4. decision_impact()  -> does using a tool's numbers (instead of the reference) change the decision?
  5. baselines()        -> fair selection policies compared against the measured oracle
  6. flops_proxy()      -> is FLOPs a good stand-in for energy? (it is what analytic predictors use)
  7. profiling_cost()   -> what it costs to simply measure every configuration
  8. config_findings()  -> Pareto front, FP16/batch effect, INT8 accuracy collapse
"""
import json, sys, os
import numpy as np, pandas as pd

# ---------------- settings (state these in the paper) ----------------
CFG = dict(
    rho=0.727,            # kg CO2e / kWh, CEA CO2 Baseline Database v20.0 (FY 2023-24), weighted average
    elec_price=0.10, gpu_hour=0.35, edge_device_cost=250.0, maint_rate=0.10, months=12,
    n_scenarios=100, img_size=96, seq_len=128,
)
TOOLS = {'CodeCarbon': 'est_codecarbon_Wh', 'Eco2AI': 'est_eco2ai_Wh', 'CarbonTracker': 'est_carbontracker_Wh',
         'ML CO2 Impact': 'est_mlco2_Wh', 'Green Algorithms': 'est_greenalg_Wh'}


# ---------------- 1. measured configurations ----------------
def load_runs(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    runs = pd.DataFrame([r for r in rows if r.get('kind') == 'run'])
    trains = {(r['model'], r['comp']): r for r in rows if r.get('kind') == 'train'}

    def train_val(model, comp, col):           # pruned models = base training + recovery fine-tune
        t = trains[(model, 'none')].get(col) or 0.0
        if comp == 'prune30':
            t += trains[(model, 'prune30')].get(col) or 0.0
        return t

    runs['e_ref'] = runs['ref_Wh'] / runs['n_samples']                 # measured Wh per inference
    runs['train_ref'] = [train_val(m, c, 'ref_Wh') for m, c in zip(runs.model, runs.comp)]
    for tool, col in TOOLS.items():
        runs['e_' + tool] = runs[col].astype(float) / runs['n_samples']
        runs['train_' + tool] = [train_val(m, c, col) for m, c in zip(runs.model, runs.comp)]
    runs['train_h'] = [train_val(m, c, 'time_s') / 3600 for m, c in zip(runs.model, runs.comp)]
    runs['mem_gb'] = np.where(runs.hw == 'gpu', runs.peak_gpu_mem_gb, runs.peak_rss_gb)
    runs['config'] = runs.model + '|' + runs.comp + '|' + runs.hw + '|' + runs.prec + '|' + runs.bs.astype(str)
    runs = runs.drop_duplicates('config', keep='last').reset_index(drop=True)
    return runs, rows


# ---------------- 2. scenarios (identical to the notebook) ----------------
def scenario_metrics(runs, s, e_col='e_ref', t_col='train_ref'):
    n_inf = s['volume'] * CFG['months']
    E = runs[t_col] + n_inf * runs[e_col]                                  # Wh over 12 months
    run_h = n_inf * (runs.latency_ms / 1000) / runs.bs / 3600
    gpu = (runs.hw == 'gpu').values
    C_c = np.where(gpu, run_h * CFG['gpu_hour'], 0.0) + runs.train_h * CFG['gpu_hour']
    C_h = np.where(gpu, 0.0, CFG['edge_device_cost'] * CFG['months'] / 36)
    C_e = np.where(gpu, 0.0, n_inf * runs[e_col] / 1000 * CFG['elec_price'])
    cost = C_h + C_e + CFG['maint_rate'] * (C_h + C_c) + C_c
    return pd.DataFrame(dict(E=E.values, CO2=E.values / 1000 * CFG['rho'], cost=np.asarray(cost),
                             L=runs.latency_ms.values, A=runs.test_acc.values, mem=runs.mem_gb.values))


def feasible(runs, met, s, acc_col='A'):
    ok = ((runs.task == s['task']).values & (met[acc_col].values >= s['A_min']) & (met.cost.values <= s['B'])
          & (met.mem.values <= s['M']) & (met.L.values <= s['T']))
    if not s['gpu']:
        ok &= (runs.hw == 'cpu').values
    return ok


def nrm(v, ok):
    v = np.asarray(v, float); lo, hi = v[ok].min(), v[ok].max()
    return np.clip((v - lo) / (hi - lo), 0, 1) if hi > lo else np.zeros_like(v)


def omega(met, ok, w):                                                     # Eq. 25 (lower is better)
    return (w[0] * nrm(met.E, ok) + w[1] * nrm(met.CO2, ok) + w[2] * nrm(met.cost, ok)
            + w[3] * nrm(met.L, ok) - w[4] * nrm(met.A, ok))


def make_scenarios(runs, n, seed=7):
    rng = np.random.default_rng(seed); S = []; tries = 0
    while len(S) < n and tries < 50 * n:
        tries += 1
        task = 'img' if len(S) % 2 == 0 else 'txt'
        sub = runs[runs.task == task]
        s = dict(task=task, gpu=bool(rng.random() < 0.6), volume=float(10 ** rng.uniform(4.0, 6.5)),
                 B=float(rng.uniform(20, 600)), A_min=float(sub.test_acc.max() - rng.uniform(1, 8)),
                 T=float(rng.choice([20, 100, 500, 2000])), M=float(rng.choice([2, 4, 8, 16])),
                 pref=str(rng.choice(['cloud', 'edge'])), w=list(rng.dirichlet(np.ones(5))),
                 readiness=list(rng.uniform(0.2, 1.0, 4)))
        met = scenario_metrics(runs, s); ok = feasible(runs, met, s)
        if ok.sum() >= 2:
            s['id'] = len(S)
            Om = omega(met, ok, s['w'])
            s['truth'] = int(np.where(ok)[0][np.argmin(Om[ok])])
            S.append(s)
    return S


def evaluate(runs, s, pick):
    """Score a chosen configuration with the measured (reference) metrics."""
    met = scenario_metrics(runs, s); ok = feasible(runs, met, s)
    Om = omega(met, ok, s['w'])
    return dict(scen=s['id'], task=s['task'], gpu=s['gpu'], volume=s['volume'], pick=runs.config[pick],
                correct=pick == s['truth'], feasible=bool(ok[pick]),
                regret=float(Om[pick] - Om[s['truth']]) if ok[pick] else np.nan,
                E=met.E[pick], CO2=met.CO2[pick], cost=met.cost[pick], L=met.L[pick], A=met.A[pick])


# ---------------- 3. tool fidelity ----------------
def tool_fidelity(runs, rows):
    out = []
    train = pd.DataFrame([r for r in rows if r.get('kind') == 'train'])
    for phase, df in [('inference (GPU)', runs[runs.hw == 'gpu']), ('inference (CPU)', runs[runs.hw == 'cpu']),
                      ('training (GPU)', train)]:
        for tool, col in TOOLS.items():
            ratio = df[col] / df['ref_Wh']
            out.append(dict(phase=phase, tool=tool, n=len(df), median_ratio=ratio.median(),
                            min_ratio=ratio.min(), max_ratio=ratio.max(),
                            MAPE=float((ratio - 1).abs().mean() * 100)))
    fid = pd.DataFrame(out)
    # ranking agreement of per-inference energy with the reference (all 80 configs, and within each task)
    rank = []
    for tool in TOOLS:
        row = dict(tool=tool)
        for name, df in [('all', runs), ('img', runs[runs.task == 'img']), ('txt', runs[runs.task == 'txt'])]:
            row['spearman_' + name] = df['e_' + tool].corr(df['e_ref'], method='spearman')
            row['kendall_' + name] = df['e_' + tool].corr(df['e_ref'], method='kendall')
        rank.append(row)
    return fid, pd.DataFrame(rank)


# ---------------- 4. does tool error change the decision? ----------------
def decision_impact(runs, S):
    """Same constrained multi-objective selection (Eq. 25/26), but the energy terms come from each tool."""
    res = []
    for s in S:
        for tool in ['reference'] + list(TOOLS):
            e_col, t_col = ('e_ref', 'train_ref') if tool == 'reference' else ('e_' + tool, 'train_' + tool)
            met = scenario_metrics(runs, s, e_col, t_col)
            ok = feasible(runs, met, s)
            if not ok.any():
                continue
            pick = int(np.where(ok)[0][np.argmin(omega(met, ok, s['w'])[ok])])
            res.append(dict(tool=tool, **evaluate(runs, s, pick)))
    R = pd.DataFrame(res)
    T = R.groupby('tool').agg(same_decision=('correct', 'mean'), feasible=('feasible', 'mean'),
                              regret=('regret', 'mean'), E=('E', 'mean'))
    T['same_decision'] *= 100; T['feasible'] *= 100
    return T.loc[['reference'] + list(TOOLS)], R


# ---------------- 5. fair selection baselines ----------------
def baselines(runs, S, dsf_csv=None):
    rng = np.random.default_rng(0); res = []
    for s in S:
        met = scenario_metrics(runs, s)
        hw_ok = ((runs.hw == 'cpu') | s['gpu']).values
        task_ok = (runs.task == s['task']).values
        acc_ok = runs.val_acc.values >= s['A_min']                      # what is known before deployment
        full_ok = feasible(runs, met, s)
        pol = {}
        # (a) original baseline: lowest energy meeting accuracy on available hardware (ignores budget/latency/memory)
        c = task_ok & hw_ok & acc_ok
        c = c if c.any() else task_ok & hw_ok
        pol['Lowest energy, accuracy only (original baseline)'] = int(np.where(c)[0][np.argmin(met.E[c])])
        # (b) lowest energy that respects every stated constraint
        pol['Lowest energy, all constraints'] = int(np.where(full_ok)[0][np.argmin(met.E[full_ok])])
        # (c) lowest latency / highest accuracy / lowest cost, all constraints
        pol['Lowest latency, all constraints'] = int(np.where(full_ok)[0][np.argmin(met.L[full_ok])])
        pol['Highest accuracy, all constraints'] = int(np.where(full_ok)[0][np.argmax(met.A[full_ok])])
        pol['Lowest cost, all constraints'] = int(np.where(full_ok)[0][np.argmin(met.cost[full_ok])])
        # (d) random feasible configuration
        pol['Random feasible'] = int(rng.choice(np.where(full_ok)[0]))
        # (e) simple engineer's rule: smallest model, FP16 batch 64 on GPU if available, else INT8 batch 1 on CPU
        small = 'ResNet18' if s['task'] == 'img' else 'TinyBERT'
        if s['gpu']:
            rule = (runs.model == small) & (runs.comp == 'none') & (runs.hw == 'gpu') & (runs.prec == 'fp16') & (runs.bs == 64)
        else:
            rule = (runs.model == small) & (runs.comp == 'none') & (runs.hw == 'cpu') & (runs.prec == 'int8') & (runs.bs == 1)
        pol["Rule of thumb (no measurement)"] = int(np.where(rule.values)[0][0])
        # (f) measured weighted-sum oracle = the reference answer (upper bound)
        pol['Measured multi-objective selection (oracle)'] = s['truth']
        for name, pick in pol.items():
            res.append(dict(method=name, **evaluate(runs, s, pick)))
    R = pd.DataFrame(res)
    if dsf_csv and os.path.exists(dsf_csv):
        D = pd.read_csv(dsf_csv)
        for label in ['GreenAI-DSF', 'GreenAI-DSF (no feedback)']:
            d = D[D.method == label]
            cfg2idx = {c: i for i, c in enumerate(runs.config)}
            for _, r in d.iterrows():
                s = S[int(r.scen)]
                res.append(dict(method=label + ' (original run)', **evaluate(runs, s, cfg2idx[r.config])))
        R = pd.DataFrame(res)
    T = R.groupby('method').agg(correct=('correct', 'mean'), feasible=('feasible', 'mean'),
                                regret=('regret', 'mean'), E=('E', 'mean'), CO2=('CO2', 'mean'),
                                cost=('cost', 'mean'), L=('L', 'mean'), A=('A', 'mean'))
    T['correct'] *= 100; T['feasible'] *= 100
    return T.sort_values('correct', ascending=False), R


# ---------------- 6. FLOPs as an energy proxy ----------------
def flops_proxy(runs):
    out = []
    for (hw, prec, bs), g in runs.groupby(['hw', 'prec', 'bs']):
        if len(g) < 4:
            continue
        out.append(dict(hw=hw, prec=prec, bs=bs, n=len(g),
                        spearman_flops_vs_energy=g.flops.corr(g.e_ref, method='spearman'),
                        lowest_flops_model=g.loc[g.flops.idxmin(), 'model'] + '|' + g.loc[g.flops.idxmin(), 'comp'],
                        lowest_energy_model=g.loc[g.e_ref.idxmin(), 'model'] + '|' + g.loc[g.e_ref.idxmin(), 'comp']))
    return pd.DataFrame(out)


# ---------------- 7. cost of measuring everything ----------------
def profiling_cost(runs, rows):
    train = [r for r in rows if r.get('kind') == 'train']
    Wh = runs.ref_Wh.sum(); hrs = runs.time_s.sum() / 3600
    gpu_hrs = runs[runs.hw == 'gpu'].time_s.sum() / 3600
    return pd.DataFrame([
        dict(item='Measure all 80 inference configurations', energy_Wh=Wh, CO2_kg=Wh / 1000 * CFG['rho'],
             time_h=hrs, cloud_cost_USD=hrs * CFG['gpu_hour']),
        dict(item='Train/fine-tune the 10 models (needed by every method)', energy_Wh=sum(r['ref_Wh'] for r in train),
             CO2_kg=sum(r['ref_Wh'] for r in train) / 1000 * CFG['rho'], time_h=sum(r['time_s'] for r in train) / 3600,
             cloud_cost_USD=sum(r['time_s'] for r in train) / 3600 * CFG['gpu_hour']),
    ])


# ---------------- 8. configuration-level findings ----------------
def config_findings(runs):
    cols = ['config', 'task', 'test_acc', 'latency_ms', 'e_ref', 'mem_gb', 'flops', 'params']
    T = runs[cols].copy(); T['mWh_per_inf'] = T.e_ref * 1000
    # Pareto front per task on (energy per inference, latency) among configs within 2 points of the best accuracy
    pareto = []
    for task, g in T.groupby('task'):
        g = g[g.test_acc >= g.test_acc.max() - 2]
        for i, r in g.iterrows():
            dom = ((g.e_ref <= r.e_ref) & (g.latency_ms <= r.latency_ms) &
                   ((g.e_ref < r.e_ref) | (g.latency_ms < r.latency_ms))).any()
            if not dom:
                pareto.append(r.config)
    T['pareto'] = T.config.isin(pareto)
    # INT8 accuracy drop vs FP32 on CPU
    q = []
    for (m, c), g in runs[runs.hw == 'cpu'].groupby(['model', 'comp']):
        a32 = g[g.prec == 'fp32'].test_acc.iloc[0]; a8 = g[g.prec == 'int8'].test_acc.iloc[0]
        q.append(dict(model=m, comp=c, fp32_acc=a32, int8_acc=a8, drop=a32 - a8,
                      method=g[g.prec == 'int8'].qmethod.iloc[0]))
    return T.sort_values(['task', 'mWh_per_inf']), pd.DataFrame(q)


def main(path, out):
    os.makedirs(out, exist_ok=True)
    runs, rows = load_runs(path)
    S = make_scenarios(runs, CFG['n_scenarios'])
    print(f'{len(runs)} configurations, {len(S)} scenarios ({sum(s["gpu"] for s in S)} with GPU)')
    fid, rank = tool_fidelity(runs, rows)
    dec, decR = decision_impact(runs, S)
    dsf_csv = os.path.join(os.path.dirname(path), 'scenario_results.csv')
    base, baseR = baselines(runs, S, dsf_csv)
    fl = flops_proxy(runs); pc = profiling_cost(runs, rows); cfg, q = config_findings(runs)
    for name, df in [('T_tool_fidelity', fid), ('T_tool_ranking', rank), ('T_decision_impact', dec),
                     ('T_baselines', base), ('T_flops_proxy', fl), ('T_profiling_cost', pc),
                     ('T_configurations', cfg), ('T_int8', q)]:
        df.to_csv(f'{out}/{name}.csv', index=name not in ('T_tool_fidelity', 'T_tool_ranking', 'T_flops_proxy',
                                                            'T_profiling_cost', 'T_configurations', 'T_int8'))
        print('\n==', name); print(df.round(4).to_string())
    baseR.to_csv(f'{out}/per_scenario_baselines.csv', index=False)
    decR.to_csv(f'{out}/per_scenario_decision_impact.csv', index=False)
    return runs, S


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
