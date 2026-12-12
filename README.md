# Replication package: Carbon-accounting tools and selection objectives for energy-aware AI deployment

Replication package for *"An Empirical Study of Carbon-Accounting Tools and Selection Objectives for Energy- and Carbon-Aware AI Deployment in Small Software Enterprises"* (Meghana R, Piyush Kumar Pareek; Nitte Meenakshi Institute of Technology).

## Contents

| Folder | What it holds |
| --- | --- |
| `notebook/` | Colab notebook that trains the ten models and measures all 80 configurations (GPU energy via NVML; CodeCarbon, Eco2AI, CarbonTracker; ML CO2 Impact and Green Algorithms formulas). |
| `rep/pass0` … `rep/pass3` | Raw measurements of the four measurement passes (one JSON line per training run, inference run and accuracy record). |
| `rep/mean4` | Mean of the four passes, used for all reported results. |
| `data/` | `results.jsonl` (= pass 0) and `scenario_results.csv` (picks of the original prediction-based GreenAI-DSF run in the notebook). |
| `analysis/greenai_study.py` | Core analysis: configurations, the 100 scenarios, tool fidelity, decision impact, policies, FLOPs proxy, profiling cost, configuration findings. |
| `revision/` | Scripts for the numbers and figures of the paper (see below). |

## Requirements

Python 3.10 or later with `numpy`, `pandas`, `scipy` and `matplotlib`. No GPU is needed for the analysis; only the notebook needs a GPU runtime.

## Reproducing the paper (run from this folder)

```
python analysis/greenai_study.py rep/mean4/results.jsonl out_mean4   # Tables 3, 4 (main columns), 6
python revision/paper_numbers.py                                      # all numbers of Sections 5.1-5.5, ranges over passes, Wilson intervals, McNemar tests
python revision/check_port.py                                         # checks that dsf_port.py reproduces the notebook's GreenAI-DSF picks (100/100)
python revision/new_analyses.py                                       # scenario draws, GPU/no-GPU and single-platform agreement, CO2 merge check, NVML-only check, CPU power, prediction variants
python revision/pred_pass0fb.py                                       # prediction variants as in Table 5 (feedback from pass 0, evaluated on the mean)
python revision/abl.py                                                # ablation of the composite score
python revision/lambda_sens.py                                        # composite-weight and scenario-order sensitivity (Section 5.4)
python revision/sensitivity.py                                        # 16 alternative scenario distributions (Table 5)
python revision/figs_fig2_fig4.py                                     # Figs. 2 and 4
python revision/figs_col.py                                           # Figs. 2 and 3 of the 10-page version (column width)
```

`revision/new_analyses.txt` holds the output of `new_analyses.py` for reference.

## License

MIT.
