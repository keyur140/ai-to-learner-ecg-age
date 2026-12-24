# 🔁 Reproduce this study

Everything you need to check or rebuild this work is in this repository. You should not need to contact the author.
Every number below is copied from the frozen files (`prereg/LOCK.json`, `configs/study.yaml`).
CI job **"Reproducibility docs match the lock"** fails if this page ever disagrees with them.

## 1. What is frozen

| Item | Value |
| --- | --- |
| Plan and software version | 1.0.1 (locked 2026-11-27T19:17:38Z) |
| Deviations | None ([DEVIATIONS.md](DEVIATIONS.md)) |
| OSF preregistration | https://osf.io/s8rdx/ (DOI [10.17605/OSF.IO/S8RDX](https://doi.org/10.17605/OSF.IO/S8RDX)) |
| Release package | `ai2human_v1.0.1.zip`, SHA-256 `9496c42a139339d01c22d86602c023fea53eb434ab2e3c6ed3efe18c610356be` (archived on OSF) |

### Lock fingerprints (SHA-256, from `prereg/LOCK.json`)

| Fingerprint | Value |
| --- | --- |
| prereg_digest | `26081e90a8882ad5a29825a0902e95df927c9f2757568d711e135f2fb4668d3c` |
| config_sha256 | `4c548d8a459ab1772a6b916b6c6b49b0b89b3fa60711646c8d4558de94747e48` |
| code_digest | `7c4ea7200b3661dbb6751772372fad21e3307f8770487634bf90f3ed339dbfbe` |
| run_script_sha256 | `e44176b4deb881402c5ee6d642a6b89385b0a24facd7219e6ab187324a2b3c72` |

## 2. Open-weight learner models (pinned Hugging Face commits)

| Model | Revision (commit hash) | Licence |
| --- | --- | --- |
| `Qwen/Qwen2.5-3B-Instruct` | `aa8e72537993ba99e69dfaafa59ed015b17504d1` | Qwen Research Licence |
| `meta-llama/Llama-3.2-3B-Instruct` | `0cb88a4f764b7a12671c53f0838cd831a0843b95` | Llama 3.2 Community Licence (gated) |
| `google/gemma-2-2b-it` | `299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8` | Gemma Terms of Use (gated) |

The run loads exactly these commits and refuses to start without them.

## 3. Frozen seeds

| What | Seed |
| --- | --- |
| Master seed | `20261026` |
| Teachers k = 0 to 4 | `20261026 + 1000k` |
| Cue selection | `20261026 + 2` (plus `1000k` for teacher k) |
| Placebo (scrambled cues) | `20261026 + 7` = `20261033` |
| Each learner | `numpy.random.SeedSequence([20261026, experiment, group, learner_index])`, experiment codes llm = 1, nets = 2, llm_blinded = 3 |

## 4. Data

PTB-XL v1.0.3 and PTB-XL+ v1.0.1 from PhysioNet (CC BY 4.0), downloaded into `data/` on the first run and checked against PhysioNet's own SHA256SUMS (`python run_study.py check-data`).
Folds: teacher 1-8, cues 9, tests 10. Fold 10 and the held-out device are the sealed confirmatory data.

## 5. Exact commands

```bash
git clone https://github.com/keyur140/ai-to-learner-ecg-age
cd ai-to-learner-ecg-age
python -m venv .venv && source .venv/bin/activate          # Python 3.13 was used
pip install -r requirements.lock                           # exact versions (GPU: install your CUDA torch build first)

# a) Check the lock (no data, safe)
python scripts/check_repro_docs.py                          # this page matches LOCK.json and the config
python run_study.py smoke                                   # fake ECGs, mock learners, about 1 minute
pytest -q

# b) Check the released package (after downloading the zip from OSF)
sha256sum ai2human_v1.0.1.zip                               # must print 9496c42a...610356be
unzip ai2human_v1.0.1.zip && cd ai2human_v03 && sha256sum -c PACKAGE_SHA256SUMS.txt   # unpacks to ai2human_v03/

# c) The confirmatory run (needs a GPU and an HF_TOKEN with access to Llama and Gemma)
export AI2HUMAN_REUSE_CACHE=0                               # needed on a 15 GB GPU such as a Tesla T4 (ISSUES.md P26, P29)
python run_study.py run
python run_study.py verify runs/<run_id>                    # re-hash every output
```

The author runs step c in many free Kaggle sessions. How that works, and what keeps it honest, is explained in [`kaggle_run/README.md`](kaggle_run/README.md).

In this repository, files added or changed after registration (documents, licence and automatic checks; never the locked files) are listed in [`OSF_REGISTRATION.md`](OSF_REGISTRATION.md), with the command to check all the others.

## 6. Every run is self-describing

Each `runs/<run_id>/` folder has `SHA256SUMS.txt` for every output, `checks.json` (self-checks C1-C17), the resolved config, and one row per learner in `learners_*.csv`.

## 7. Cite and licence

How to cite: [`CITATION.cff`](CITATION.cff). Licences: [`LICENSE`](LICENSE), [`LICENSING.md`](LICENSING.md), [`NOTICE.md`](NOTICE.md).
