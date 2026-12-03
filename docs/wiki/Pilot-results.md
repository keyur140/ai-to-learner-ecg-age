# Pilot results (exploratory)

> These numbers come from an **exploratory pilot** on PTB-XL folds 1-9: teacher on folds 1-7, cues from fold 8, tests on fold 9. They test no hypothesis. Each number is read from the run files in [`pilot/`](https://github.com/keyur140/ai-to-learner-ecg-age/tree/main/pilot) by `scripts/make_figures.py`.

## Benchmarks (fold 9, 610 ECGs)

| Method | Accuracy | AUROC |
| --- | --- | --- |
| AI teacher (1D ResNet, raw ECG) | 92.6% | 0.985 |
| Logistic regression on the 18 measurements | 88.4% | 0.947 |
| Surrogate model on the 6 AI cues | 86.2% | |
| The 6 AI cue rules as a simple tally | 82.0% | |
| Placebo rules as a tally | 46.6% | |

![Benchmarks](https://raw.githubusercontent.com/keyur140/ai-to-learner-ecg-age/main/docs/figures/benchmarks.png)

## The six cues the AI taught (pilot)

| # | Rule | Teachers that chose it |
| --- | --- | --- |
| 1 | PR interval: in older adults it tends to be higher (cut-point about 158 ms) | 5 of 5 |
| 2 | T-wave height, lead II: in older adults it tends to be lower (about 0.22 mV) | 5 of 5 |
| 3 | R-wave height, lead aVL: in older adults it tends to be higher (about 0.41 mV) | 5 of 5 |
| 4 | QTc (Bazett): in older adults it tends to be higher (about 428 ms) | 3 of 5 |
| 5 | S-wave depth, lead V1: in older adults it tends to be higher (about -0.78 mV) | 3 of 5 |
| 6 | QRS axis: in older adults it tends to be lower (about 33 degrees) | 5 of 5 |

All the teachers that chose a cue agreed on its direction.

## Experiment A: Qwen2.5-3B, 30 learners per group, bias-corrected accuracy after training

| Run | No training | Feedback only | AI cues | Scrambled | H1 (cues minus feedback) | H7 (cues minus scrambled) |
| --- | --- | --- | --- | --- | --- | --- |
| Main | 49.9% | 69.2% | 65.3% | 58.7% | -3.9 points | +6.6 points, Holm p = 0.02 |
| Blinded | 44.7% | 66.0% | 66.6% | 63.0% | +0.7 points | +3.6 points, Holm p = 0.13 |

![Experiment A](https://raw.githubusercontent.com/keyur140/ai-to-learner-ecg-age/main/docs/figures/pilot_expA.png)

**In plain words:** practice with feedback helped a lot, but the cues did **not** beat feedback (H1). Real cues beat scrambled cues in the main run (H7). The pilot used one model and few learners, and its answer read-out was later made finer (issue P23), so it settles nothing.

## Experiment B: small nets, 4 to 128 practice ECGs
At no practice size did cues beat feedback, and scrambled cues did as well as real ones. Because of this, Experiment B is now secondary (decision D13).

![Experiment B](https://raw.githubusercontent.com/keyur140/ai-to-learner-ecg-age/main/docs/figures/pilot_expB_sweep.png)
