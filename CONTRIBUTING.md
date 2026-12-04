# Contributing

*AI-to-learner knowledge transfer study (ECG age). Author: KEYUR SHAILESHKUMAR PATEL (ORCID https://orcid.org/0009-0008-5261-043X). Conducted independently; not an official Brunel University London project.*

Thank you for your interest. This is a **preregistered** study ([OSF, DOI 10.17605/OSF.IO/S8RDX](https://doi.org/10.17605/OSF.IO/S8RDX)), so contributions follow one firm rule.

## The rule: the frozen plan does not change

`prereg/`, `configs/study.yaml`, everything in `src/` and `run_study.py` are fingerprinted in `prereg/LOCK.json`. The automatic `lock` check fails if any of them changes. A change there would make the confirmatory run a deviation from the registered plan, so pull requests that touch these files will not be merged before the confirmatory run. If you find a bug in them, please open an issue instead. It will be logged in `ISSUES.md`, and any fix will be reported as a deviation (`DEVIATIONS.md`, and `--allow-deviation` in the run).

## Very welcome

- **Reproduction reports.** Run `python run_study.py smoke` or `python run_study.py validate --quick`, then open an issue with the "Reproduction report" template. Say whether your numbers matched.
- Bugs, unclear documentation, typos and broken links, using the issue templates.
- Questions and ideas in [Discussions](../../discussions).
- Changes to the documentation, tests or tooling that leave the locked files alone.

## How to send a pull request

1. Fork, make a branch, and keep the change small.
2. Run `pytest -q` and `python run_study.py smoke` (both use fake data only, and take a few minutes on CPU).
3. Describe what you changed and why. Never commit data from PTB-XL, model weights you did not produce, tokens or keys.

## Data and models

PTB-XL and PTB-XL+ are CC BY 4.0 (Wagner et al., 2020; Strodthoff et al., 2023). They are downloaded from PhysioNet by the code and are not stored in this repository. Learner models keep their own licences.

By contributing you agree that your code is released under AGPL-3.0-only and your text under CC BY 4.0, like the rest of this repository, and that you follow the [Code of Conduct](CODE_OF_CONDUCT.md). Because the author also offers a [commercial licence](COMMERCIAL.md), code contributions can only be merged if you agree in writing (a sentence in your pull request is enough) that the author may release your contribution under both AGPL-3.0 and the commercial licence.
