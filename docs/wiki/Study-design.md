# Study design

The full, binding text is [`prereg/preregistration.md`](https://github.com/keyur140/ai-to-learner-ecg-age/blob/main/prereg/preregistration.md). This page is a summary.

## 1. The AI teacher
A 1D ResNet (64 channels, 4 blocks) learns to tell **younger** (39 or under) from **older** (65 or over) adults from raw 100 Hz 12-lead ECGs in PTB-XL. It trains on folds 1-8, and ages 40-64 are left out. Five teachers are trained with different seeds.

## 2. Pulling out its strategy
On fold 9, using the **teachers' guesses** (not the true ages), an L1 logistic surrogate with stability selection picks measurements from a fixed panel of 18 ECG numbers. A measurement becomes a cue only if **at least 3 of the 5 teachers** choose it. Each cue becomes a plain rule with a direction and a cut-point, and 5 to 8 rules are kept.

## 3. Four groups, randomised per learner

| Group | Experiment A: language models | Experiment B: small neural nets |
| --- | --- | --- |
| ⬜ No training | Neutral lesson, no examples | Shuffled-label practice |
| 🟦 Feedback only | Neutral lesson + practice cases with answers | 64 labelled practice ECGs |
| 🟧 AI cues | Cue lesson + the AI's clearest cases + the same practice | Same, plus an extra loss on the cue values |
| 🟩 Scrambled cues | Placebo lesson in the same format + the same practice | Same, with scrambled cue values |

The placebo rules are drawn again until, used as a simple tally, they score between 45% and 55% on the cue fold. That keeps the placebo neutral.

## 4. Tests within each learner
Each learner is tested **before** teaching, **after** (primary), **after an interfering task**, and on ECGs from a **recording device never used anywhere else**. Every test is half younger and half older.

## 5. Learners and sample size
- **Experiment A (primary):** Qwen2.5-3B, Llama-3.2-3B and Gemma-2-2B, pinned to exact commits. There are 1,002 learners per group, plus a blinded run where measurement names are hidden. A model counts only if it passes a known-answer gate and is not "flat".
- **Experiment B (secondary):** small neural nets, 1,002 per group.

## 6. Hypotheses
- **H1 (primary):** AI cues beat feedback-only practice on the post-test by **at least 3 points** (one-sided Welch test, alpha 0.05). If H1 is not supported, a TOST equivalence test with a 3-point margin says whether the result is a true null.
- H2-H6: other contrasts, retention, transfer and gain. **H7:** real cues beat scrambled cues. All are Holm-corrected.
- Experiment A is scored with **bias-corrected accuracy**: each learner's items are split at its own median P(older), so chance is 50% whatever letter it favours.
