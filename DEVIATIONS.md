# Deviations from the preregistration

*AI-to-learner knowledge transfer study (ECG age). Author: KEYUR SHAILESHKUMAR PATEL (ORCID https://orcid.org/0009-0008-5261-043X).*

Any change made after `python run_study.py freeze` is listed here, with the date, what changed, why, and whether it could have been influenced by seeing results. The run script also writes deviations into every report automatically (`--allow-deviation "reason"`).

| # | Date | What changed | Why | Seen any confirmatory results before the change? |
| --- | --- | --- | --- | --- |
| 1 | 2026-12-15 | Software 1.0.2: one line in `src/ai2human/llm_backends.py` (`old.crop(n)` became `old.crop(n - len(old_ids))`) and the version number; `prereg/LOCK.json` re-written with the new code fingerprint. The registered plan (`prereg/*.md`), the settings (`configs/study.yaml`) and `run_study.py` are unchanged, and their fingerprints are the same as in the registered 1.0.1 lock. | With the locked transformers 5.20.2, `DynamicCache.crop()` accepts only a negative number of tokens to remove, so the prompt cache switched itself off and the plain fallback ran out of memory on a 15 GB GPU (ISSUES.md P26). The fix keeps the same computation: every run checks the cache against the plain path (pilot-mode test on folds 1-9: difference 0.0000). Author's decision D21. | No. Found in a pilot-mode test on folds 1-9; the confirmatory test fold and held-out device are still sealed. |

**Update, 2026-12-22.** Deviation 1 turned out not to be necessary: the registered version 1.0.1 already documents a setting that avoids the fault (ISSUES.md P29). No confirmatory data have been opened. Whether the deviation is withdrawn is the author's decision, which will be recorded here and on OSF.
