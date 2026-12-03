# Glossary

| Term | Meaning here |
| --- | --- |
| **Teacher** | The neural network that learns to tell age groups from raw ECGs |
| **Cue** | A plain rule about one ECG measurement, taken from what the teacher uses |
| **Learner** | One language-model or small-net "participant" with its own seed and ECGs |
| **Feedback only** | Practice cases with correct answers, plus a neutral lesson, but no cues |
| **Scrambled cues** | A placebo lesson in the same format, with rules that don't work (45-55% on their own) |
| **Bias-corrected accuracy** | The primary score in Experiment A. Each learner's items are split at its own median P(older), so chance is 50% |
| **Flat learner** | More than half of its answers tie at its own median, so they can't be ranked |
| **Known-answer gate** | A model must follow one explicit rule at least 85% of the time before its learners count |
| **Blinded run** | Measurement names replaced by "Measure 1-18", so stored knowledge can't help |
| **Fold** | One of PTB-XL's 10 fixed patient splits. Fold 10 is the sealed test set |
| **Held-out device** | ECGs from one recording device, used only for the transfer test |
| **Lock** | SHA-256 fingerprints of the plan, settings and code in `prereg/LOCK.json` |
| **Holm correction** | Adjusts p-values when several hypotheses are tested together |
| **TOST** | Two one-sided tests, used to show a difference is smaller than 3 points |
| **Exploratory** | Looked at to learn, not to test a hypothesis |
