# Integrity and preregistration

## What was registered
- **OSF:** [osf.io/s8rdx](https://osf.io/s8rdx/), DOI [10.17605/OSF.IO/S8RDX](https://doi.org/10.17605/OSF.IO/S8RDX). Registered 2026-11-27 at 23:56 UTC on the OSF Preregistration template, and public.
- **Archived with it:** the plan PDF, the pilot disclosure PDF, `LOCK.json`, the synthetic validation report, and the full package `ai2human_v1.0.1.zip`. All are in the folder *Archive of OSF Storage*, and every SHA-256 was checked after archiving.

## Lock fingerprints (`prereg/LOCK.json`, locked 2026-11-27T19:17:38Z)

| What | SHA-256 |
| --- | --- |
| Plan + pilot disclosure | `26081e90a8882ad5a29825a0902e95df927c9f2757568d711e135f2fb4668d3c` |
| Settings | `4c548d8a459ab1772a6b916b6c6b49b0b89b3fa60711646c8d4558de94747e48` |
| Code | `7c4ea7200b3661dbb6751772372fad21e3307f8770487634bf90f3ed339dbfbe` |
| Run script | `e44176b4deb881402c5ee6d642a6b89385b0a24facd7219e6ab187324a2b3c72` |

`python run_study.py run` stops if any of these changes. Running anyway requires `--allow-deviation "reason"`, and the reason is printed in the report.

## Deviations
None. A code fix (software 1.0.2) was declared as deviation 1 on 15 December 2026 and withdrawn on 22 December, before any confirmatory data were opened, because the registered code already documents a setting that avoids the fault. The full record is in [`DEVIATIONS.md`](https://github.com/keyur140/ai-to-learner-ecg-age/blob/main/DEVIATIONS.md).

## What the author saw, and when

| When | What was seen |
| --- | --- |
| Before the pilot | Synthetic data only (validation, no PTB-XL file opened) |
| Pilot, Nov 2026 | Folds 1-9: teacher behaviour, cues, exploratory group results (30 learners per group) |
| Never | Fold 10 and the held-out recording device (sealed; self-check C15 confirmed this in the pilot) |

Every change made after the pilot, with its date and reason, is in [`prereg/PILOT_DISCLOSURE.md`](https://github.com/keyur140/ai-to-learner-ecg-age/blob/main/prereg/PILOT_DISCLOSURE.md) (part of the registration), [`DECISIONS.md`](https://github.com/keyur140/ai-to-learner-ecg-age/blob/main/DECISIONS.md) and [`ISSUES.md`](https://github.com/keyur140/ai-to-learner-ecg-age/blob/main/ISSUES.md).

## Self-checks C1-C17
Every run recomputes key results a second, independent way. This covers patient overlap, data roles, re-drawing learners from their seeds, accuracies from item files, a hand-written Welch test, Holm, a leak scan, letter balance, gate decisions, teacher weight hashes, sealed data unused, cue consensus votes, and the placebo score. A failed check appears at the top of the report.

## Plan checked against the code
`freeze_audit/audit_prereg_vs_code.py` compares 71 fixed numbers and rules in the plan with the config and code. All 71 agree.
