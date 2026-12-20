# GraphGuard | DSSC5112: Artificial Intelligence
## Draft for project defense

**Classroom proof of concept. All event records and labels are synthetic. No production, bank, or IEEE-CIS records are included.** The original course materials were not edited.

The midterm proposal was a heterogeneous GNN for transaction fraud, with cards, devices and merchants, a temporal baseline comparison, and explanation and latency goals. This package continues the relational design through an implemented **fixed causal graph-feature pipeline**, not through a fitted RGCN/GATv2. It does not substantiate the proposed +0.03 AP gain, high absolute AP/recall, full XAI fidelity or service latency targets.

## What to open
- **GraphGuard_Defense_Draft.pdf**: seven slides in English.
- **Defense_Script.md**: spoken outline, demo and likely questions.
- **graphguard_eval.py**, **evidence/results.json**, **evidence/results.csv**: runnable experiment and its recorded evidence.
- **build_defense.py**: rebuilds the slides from the evidence; run it only from a writable copy.

## Reproduction

Use Python, NumPy and scikit-learn. Matplotlib is needed only to regenerate the PDF. Tested versions: Python 3.11.9, NumPy 2.3.4, scikit-learn 1.7.2, Matplotlib 3.10.7 on arm64 macOS. No downloads are performed by these scripts. Run in this directory:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 graphguard_eval.py --n 24000 --seeds 21 42 84 --out evidence_reproduced
python3 build_defense.py
```

The first command does not overwrite the packaged evidence. It trains all five models and asserts that changes to future records do not affect prior features. Runtime percentiles may differ across machines or load; the scores can also vary with library versions. The PDF builder uses the packaged `evidence/results.json`.

## Results to defend, and what they mean

Average precision (AP) below is the scikit-learn non-interpolated precision–recall summary, not trapezoidal PR-AUC. Each number is the mean across three synthetic timelines; standard deviation is in the JSON and slide 4. All models use the same 70/15/15 time split per seed (16,800 / 3,600 / 3,600). Fitting uses the training portion. The threshold is selected from validation negatives (at most 1% validation FPR) and then fixed on test.

| Model | Test AP | Test recall | Test FPR |
|---|---:|---:|---:|
| Logistic, tabular | 0.058 | 3.3% | 0.78% |
| Logistic, graph | 0.083 | 10.9% | 1.89% |
| Histogram gradient boosting, tabular | 0.051 | 3.3% | 0.98% |
| Histogram gradient boosting, graph | 0.065 | 6.2% | 1.49% |
| Histogram gradient boosting, no device history | 0.044 | 2.3% | 0.94% |

- Adding graph history increased mean test AP for both model families in these synthetic runs. Paired HGB average AP difference was **+0.0137**, below the midterm +0.03 goal. Do not claim statistical significance, domination at equal FPR, or improvement on real transactions. Test positive prevalence was 2.56–2.94%.
- The shared-device pattern was explicitly built into the generator, with a late-period shift. The ablation is a pipeline check. Both graph models exceeded 1% test FPR despite the validation threshold, so this test did not meet the intended operating point.
- The single-case explanation sets the device block to zero and compares scores. This may be out-of-distribution, is not causal, and does not implement GNNExplainer or SHAP.
- Local per-event p99, measured for HGB graph over 400 events per seed: about **0.34–0.47 ms** for a lightweight in-memory feature snapshot, score, and state update. No serving, storage/network I/O or explanation is included. This cannot verify the proposed service <50 ms SLA.

## Inputs still needed before finalizing

1. Check the current rubric and submission format; in the teacher's announcement, groups defend **11 or 18 December 2026 at 19:00 Almaty time**. No individual date is established here.
2. Confirm final team contributions and authorized data, benchmark split and model scope. Never present planned algorithms or old slide numbers as implemented/measured without evidence.
3. Repeat comparable tabular/graph experiments on approved data, record a no-leakage feature audit, confidence intervals or more seeds, and a frozen threshold stress test. Add true graph learning or formal explanation only after running and validating those components. Verify the course's required AI-use disclosure and follow it.
