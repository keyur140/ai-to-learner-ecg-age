# OSF registration

*AI-to-learner knowledge transfer study (ECG age). Author: KEYUR SHAILESHKUMAR PATEL (ORCID https://orcid.org/0009-0008-5261-043X). Conducted independently; not an official Brunel University London project.*

| | |
| --- | --- |
| Registration | https://osf.io/s8rdx/ |
| DOI | [10.17605/OSF.IO/S8RDX](https://doi.org/10.17605/OSF.IO/S8RDX) |
| Template | OSF Preregistration |
| Registered | 2026-11-27, 23:56 UTC; public |
| Plan version | 1.0.1 (`prereg/preregistration.md`, `prereg/PILOT_DISCLOSURE.md`) |
| Confirmatory data seen before registering | None (PTB-XL fold 10 and the held-out device were never opened) |

## Lock fingerprints (SHA-256, `prereg/LOCK.json`, locked 2026-11-27T19:17:38Z)

| What | SHA-256 |
| --- | --- |
| Plan + pilot disclosure | `26081e90a8882ad5a29825a0902e95df927c9f2757568d711e135f2fb4668d3c` |
| Settings (`configs/study.yaml`) | `4c548d8a459ab1772a6b916b6c6b49b0b89b3fa60711646c8d4558de94747e48` |
| Code (`src/**/*.py`) | `7c4ea7200b3661dbb6751772372fad21e3307f8770487634bf90f3ed339dbfbe` |
| Run script (`run_study.py`) | `e44176b4deb881402c5ee6d642a6b89385b0a24facd7219e6ab187324a2b3c72` |

## Files archived with the registration

All five were checked after archiving: the SHA-256 on OSF matches the local file.

| File | SHA-256 |
| --- | --- |
| `LOCK.json` | `8354417e221b2f8703f3fc62ef9a0cbc5c67e9c3baf709a7c1d6d1d5acfcbe07` |
| `PILOT_DISCLOSURE_v1.0.1.pdf` | `e672f91c8e6face83b59ccde6d48a6c749b981d9c9e5447bd198715da6f5bc92` |
| `VALIDATION_REPORT.pdf` | `eb585c86296d209235cf65d31f17e50d0e621e5e8fb89804393bd9efe3fff65a` |
| `ai2human_v1.0.1.zip` | `9496c42a139339d01c22d86602c023fea53eb434ab2e3c6ed3efe18c610356be` |
| `preregistration_v1.0.1.pdf` | `4fbf094c550d0ba977bd420afe708572ebde33d78354f5df6de02eb7080ed23b` |

## Checks before and after submitting

- The answer boxes were built word for word from `prereg/preregistration.md`. The only changes were removing Markdown marks and writing out the characters that OSF does not accept.
- Before submitting, the draft was read back from OSF and checked: 91 of 91 checks passed. These covered every answer, the tick boxes, the required fields, the file hashes, the lock fingerprints, the absence of any email, and draft status.
- After submitting, the registration was read back: every answer is identical to the plan.

## Updates posted on the registration

OSF keeps every version of the registration, so the original answers stay visible. Both updates were written before any confirmatory data were opened.

| Submitted | Public since | What it says |
| --- | --- | --- |
| 2026-12-18 | 2026-12-21 | Deviation 1: a one-line code fix, software 1.0.2 |
| 2026-12-22 | 2026-12-25 | Deviation 1 is withdrawn: the confirmatory run uses the registered software 1.0.1, unchanged |

## Note on this repository after registration

The locked files (`prereg/`, `configs/study.yaml`, `src/` and `run_study.py`) are byte-identical to the registered version. From 18 December 2026 the main branch held software 1.0.2 for a few days. That version is withdrawn (see `DEVIATIONS.md`), and no confirmatory run used it.

After registration, these files were added or edited:

- Documents: `README.md`, `ISSUES.md`, `DECISIONS.md`, `DEVIATIONS.md`, `CHANGELOG.md`, `CITATION.cff`, `REPRODUCE.md`, `NOTICE.md`, this file, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `docs/RELEASE_NOTES_v1.0.1.md` and `docs/wiki/`
- Licence change to AGPL-3.0 on 2026-12-04 (the registered version stays MIT): `LICENSE`, `LICENSING.md`, `COMMERCIAL.md`, `Dockerfile`
- Automatic checks and the live results page: `.github/`, `.zenodo.json`, `scripts/check_repro_docs.py`, `tests/test_registered_setting.py`, `site/`
- The scripts that carry the run from one free Kaggle session to the next; they download the registered code and do not change it: `kaggle_run/`
- Copies of locks: `freeze_audit/LOCK_v1.0.1_registered.json` (the registered lock) and `freeze_audit/LOCK_v1.0.2_withdrawn.json`

Every other file matches `PACKAGE_SHA256SUMS.txt`, which describes the registered package `ai2human_v1.0.1.zip`. To check them:

```bash
grep -v -e ./README.md -e ./CITATION.cff -e ./LICENSE -e ./Dockerfile -e ./ISSUES.md -e ./CHANGELOG.md -e ./DECISIONS.md -e ./DEVIATIONS.md PACKAGE_SHA256SUMS.txt | sha256sum -c
```

The automatic `lock` check confirms on every push that the locked files match `prereg/LOCK.json`.
