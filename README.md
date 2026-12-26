<p align="center">
  <img src="https://raw.githubusercontent.com/keyur140/keyur140/main/assets/kp26-banner.png" alt="KP26 Research Lab — Keyur Patel" width="720"></p> <p align="center"><img src="https://capsule-render.vercel.app/api?type=waving&color=0:D55E00,50:CC79A7,100:6C5CE7&height=150&section=header&text=AI-to-learner%3A%20ECG%20age&fontColor=ffffff&fontSize=44&desc=Can%20a%20learner%20pick%20up%20a%20skill%20it%20never%20had%2C%20from%20cues%20pulled%20out%20of%20an%20AI%3F&descSize=15&descAlignY=72" alt="AI-to-learner: ECG age" width="100%"/>
</p>

<div align="center">

# 🫀 AI-to-learner knowledge transfer: ECG age

**Can a learner pick up a skill it never had, from cues pulled out of an AI?**

A preregistered, fully computational study. No human participants.

**A KP26 Research Lab project**

[![Preregistration](https://img.shields.io/badge/preregistration-frozen%20v1.0.1-0072B2?style=for-the-badge)](prereg/preregistration.md)
[![Status](https://img.shields.io/badge/confirmatory%20run-not%20yet%20done-E69F00?style=for-the-badge)](#-where-the-study-stands)
[![Pilot](https://img.shields.io/badge/pilot-exploratory%20only-CC79A7?style=for-the-badge)](pilot/README.md)
[![OSF DOI](https://img.shields.io/badge/OSF%20DOI-10.17605%2FOSF.IO%2FS8RDX-0072B2?style=for-the-badge)](https://doi.org/10.17605/OSF.IO/S8RDX)
[![Zenodo DOI](https://zenodo.org/badge/1474807967.svg)](https://zenodo.org/badge/latestdoi/1474807967)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/keyur140/ai-to-learner-ecg-age/badge)](https://scorecard.dev/viewer/?uri=github.com/keyur140/ai-to-learner-ecg-age)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18014/badge)](https://www.bestpractices.dev/projects/18014)

[![tests](https://github.com/keyur140/ai-to-learner-ecg-age/actions/workflows/tests.yml/badge.svg)](https://github.com/keyur140/ai-to-learner-ecg-age/actions/workflows/tests.yml)
[![Code: AGPL-3.0](https://img.shields.io/badge/code-AGPL--3.0--only-009E73)](LICENSE)
[![Commercial licence](https://img.shields.io/badge/commercial-licence%20available-D55E00)](COMMERCIAL.md)
[![Text: CC BY 4.0](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-009E73)](https://creativecommons.org/licenses/by/4.0/)
[![Python 3.10-3.13](https://img.shields.io/badge/python-3.10--3.13-56B4E9)](requirements.txt)
[![Data: PTB-XL](https://img.shields.io/badge/data-PTB--XL%201.0.3-56B4E9)](https://physionet.org/content/ptb-xl/1.0.3/)
[![Self-checks](https://img.shields.io/badge/self--checks-C1--C17-0072B2)](#8-rigor-built-in)
[![SHA-256](https://img.shields.io/badge/every%20file-SHA--256%20hashed-555555)](prereg/LOCK.json)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0008--5261--043X-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0008-5261-043X)

</div>

**Author:** KEYUR SHAILESHKUMAR PATEL, KP26 Research Lab (independent) · ORCID [0009-0008-5261-043X](https://orcid.org/0009-0008-5261-043X)<br>
MSc Artificial Intelligence student, Department of Computer Science, Brunel University London, UK · Independent researcher<br>
*Conducted independently; not an official Brunel University London project. KP26 Research Lab is the author's personal research name; it is not a registered company.*<br>
**Lab contact:** [kp26.research.lab@gmail.com](mailto:kp26.research.lab@gmail.com)

> [!IMPORTANT]
> **What exists today, in plain words.** The plan for the study is written down and **frozen** (version 1.0.1, 27 November 2026), with SHA-256 fingerprints of the plan, the settings and the code in [`prereg/LOCK.json`](prereg/LOCK.json). It is registered on OSF: [doi.org/10.17605/OSF.IO/S8RDX](https://doi.org/10.17605/OSF.IO/S8RDX). The real test has **not been run yet**: it needs a GPU, and its test data (PTB-XL fold 10 and one recording device) are sealed and have never been opened. Everything with real data in this repository comes from an **exploratory pilot** on other folds and does not test any hypothesis.

---

## 💡 The idea in one minute

1. 🤖 **An AI teacher** learns to tell **younger** (under 40) from **older** (65 and over) adults from a raw 12-lead ECG ([PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/)).
2. 🔍 **Its strategy is pulled out** as 5 to 8 plain rules over 18 standard ECG measurements. A real rule from the pilot: *"PR interval: in older adults it tends to be higher (cut-point about 158 ms; lower points to younger)."* Five teachers vote; a rule needs 3 of 5 votes.
3. 🧑‍🎓 **Machine learners are taught** in one of four ways and tested before, right after, after an interfering task, and on ECGs from a device never seen before:

| Group | What the learner gets |
| --- | --- |
| ⬜ **No training** | Nothing, just the tests |
| 🟦 **Feedback only** | 24 practice ECGs with the right answer, and a neutral lesson of the same length |
| 🟧 **AI cues** | The same practice, plus the AI's rules as a lesson |
| 🟩 **Scrambled cues** (placebo) | The same practice, plus a lesson in the same format with rules that do not work |

- **Experiment A (primary):** open-source language models (Qwen2.5-3B, Llama-3.2-3B, Gemma-2-2B), taught in words, **1,002 learners per group**, plus a blinded run where measurement names are hidden.
- **Experiment B (secondary):** small neural nets, taught with data.
- **H1, the main question:** do AI cues beat feedback-only practice by at least **3 points** (one-sided Welch test, alpha 0.05)?
- **H7:** do the AI's real cues beat scrambled cues?

```mermaid
flowchart LR
    A[PTB-XL ECGs] --> B[AI teacher<br>1D ResNet x5]
    B --> C[Cue extraction<br>3 of 5 teachers agree]
    C --> D[5-8 plain rules]
    D --> E1[Experiment A<br>language models]
    D --> E2[Experiment B<br>small nets]
    E1 --> F[Tests: before, after,<br>after interference, new device]
    E2 --> F
    F --> G[Preregistered analysis<br>+ SHA-256 hashes]
    classDef data fill:#56B4E9,stroke:#0072B2,color:#000
    classDef ai fill:#0072B2,stroke:#003f63,color:#fff
    classDef cue fill:#E69F00,stroke:#9a6a00,color:#000
    classDef learn fill:#D55E00,stroke:#8a3d00,color:#fff
    classDef test fill:#009E73,stroke:#00664a,color:#fff
    class A data
    class B ai
    class C,D cue
    class E1,E2 learn
    class F,G test
```

---

## 📍 Where the study stands

| Step | Status |
| --- | --- |
| Design, code, self-checks C1-C17 | ✅ done |
| Synthetic validation (fake worlds with known answers) | ✅ done, 26 of 31 expectations met ([report](validation/VALIDATION_REPORT.pdf)) |
| Exploratory pilot on real data, folds 1-9 | ✅ done ([report](pilot/EXPLORATORY_PILOT_REPORT.pdf), [follow-up](pilot/PILOT_FOLLOWUP.md)) |
| Plan checked against the code, point by point | ✅ 71 of 71 agree ([audit](freeze_audit/audit_prereg_vs_code.json)) |
| Preregistration frozen | ✅ version 1.0.1, 2026-11-27 ([plan](prereg/preregistration.md), [pilot disclosure](prereg/PILOT_DISCLOSURE.md), [lock](prereg/LOCK.json)) |
| OSF registration | ✅ public, registered 2026-11-27 ([osf.io/s8rdx](https://osf.io/s8rdx/), DOI [10.17605/OSF.IO/S8RDX](https://doi.org/10.17605/OSF.IO/S8RDX); details in [`OSF_REGISTRATION.md`](OSF_REGISTRATION.md)) |
| Confirmatory run (fold 10, held-out device, 3 models) | ⏳ not started; needs a GPU |

### 🔒 Lock fingerprints (SHA-256)

| What | Fingerprint |
| --- | --- |
| Plan + pilot disclosure (`prereg/*.md`) | `26081e90a8882ad5a29825a0902e95df927c9f2757568d711e135f2fb4668d3c` |
| Settings (`configs/study.yaml`) | `4c548d8a459ab1772a6b916b6c6b49b0b89b3fa60711646c8d4558de94747e48` |
| Code (`src/**/*.py`) | `7c4ea7200b3661dbb6751772372fad21e3307f8770487634bf90f3ed339dbfbe` |
| Run script (`run_study.py`) | `e44176b4deb881402c5ee6d642a6b89385b0a24facd7219e6ab187324a2b3c72` |

Locked at 2026-11-27T19:17:38Z (version 1.0.1; the 1.0.0 lock it replaces is kept in [`freeze_audit/`](freeze_audit/)). If any of these files change, `python run_study.py run` stops.

These are the fingerprints registered on OSF, and there are no deviations. A code fix declared on 15 December 2026 (software 1.0.2) turned out not to be needed and was withdrawn on 22 December, before any confirmatory data were opened (see [`DEVIATIONS.md`](DEVIATIONS.md)).

---

## 📊 Benchmarks (pilot, real data)

> [!NOTE]
> All numbers below are from the **exploratory pilot** on PTB-XL folds 1-9 (teacher trained on folds 1-7, cues from fold 8, tests on fold 9, 610 ECGs). They are not results of the study. Every number is read from the run files by [`scripts/make_figures.py`](scripts/make_figures.py); nothing is typed in by hand.

<p align="center"><img src="docs/figures/benchmarks.png" width="760" alt="Bar chart of accuracy on the pilot test fold: AI teacher 92.6%, logistic regression on 18 measurements 88.4%, surrogate on 6 cues 86.2%, 6 cue rules as a tally 82.0%, placebo rules 46.6%"></p>

| Method (pilot test fold, 610 ECGs) | Accuracy | AUROC |
| --- | --- | --- |
| 🟦 AI teacher (1D ResNet on the raw ECG) | **92.6%** | 0.985 |
| 🟦 Logistic regression on the 18 measurements (baseline) | 88.4% | 0.947 |
| 🟨 Surrogate model on the 6 AI cues | 86.2% | |
| 🟧 The 6 AI cue rules as a simple tally | 82.0% | |
| 🟩 Placebo rules as a tally (meant to be near 50%) | 46.6% | |

In plain words: the AI is very good at the task, and its strategy survives being squeezed into six simple rules (82%). The placebo rules are close to chance, as designed.

---

## 🧪 Pilot results (exploratory, folds 1-9)

### Experiment A: language-model learners (Qwen2.5-3B, 30 per group)

<p align="center"><img src="docs/figures/pilot_expA.png" width="900" alt="Bias-corrected accuracy by group and test, main and blinded runs"></p>

| Run, post-test | No training | Feedback only | AI cues | Scrambled | H1: cues minus feedback | H7: cues minus scrambled |
| --- | --- | --- | --- | --- | --- | --- |
| Main | 49.9% | 69.2% | 65.3% | 58.7% | -3.9 points (not supported) | +6.6 points, Holm p = 0.02 |
| Blinded | 44.7% | 66.0% | 66.6% | 63.0% | +0.7 points (not supported) | +3.6 points, Holm p = 0.13 |

> [!WARNING]
> **Honest reading.** In the pilot, practice with feedback helped a lot, but the AI's cues did **not** beat feedback-only practice (H1). Real cues beat scrambled cues in the main run (H7). The pilot used one model, 30 learners per group, and a coarser answer read-out that was fixed afterwards (issue P23), so it cannot settle anything. This is exactly why the real test is preregistered.

### Experiment B: small neural nets (secondary)

<p align="center"><img src="docs/figures/pilot_expB_sweep.png" width="640" alt="Accuracy after training against number of practice ECGs, 4 to 128"></p>

With 4 to 128 labelled practice ECGs, nets given the AI's cues never beat nets given feedback only, and scrambled cues did as well as real ones. This is why Experiment B is now **secondary** (decision D13).

---

## ✅ Is the test fair? Synthetic validation

The whole pipeline was also run on fake worlds where the right answer is known (no PTB-XL file was opened for this), and the statistics were simulated at full size (1,002 learners per group, 4,000 simulated studies per point).

<p align="center"><img src="docs/figures/validation_power.png" width="640" alt="Chance of a yes for H1 by true difference"></p>

| Property | Result |
| --- | --- |
| False "yes" for H1 when there is no real difference | 0.00% |
| Welch test alone, no real difference | 5.2% (as it should be, about 5%) |
| Chance of "yes" for H1 if the true gain is 3 / 3.5 / 4 points | 49% / 97% / 99.95% |
| Holm family-wise error | 3.75% |
| Expectations met across 6 fake worlds | 26 of 31 (each miss is listed in the [report](validation/VALIDATION_REPORT.pdf)) |
| Two runs from scratch | byte-identical |

---

## 📒 Live results page

The ledger of every preregistered hypothesis, next to what was found, is at **[keyur140.github.io/ai-to-learner-ecg-age](https://keyur140.github.io/ai-to-learner-ecg-age/)**. It reads its numbers from the repository files, and the results appear there only after the confirmatory run.

## 🔁 Reproduce or verify

Exact commands, pinned model commits, frozen seeds and every SHA-256 fingerprint are in [`REPRODUCE.md`](REPRODUCE.md). Credits and licences of everything used are in [`NOTICE.md`](NOTICE.md). CI checks on every push that `REPRODUCE.md` still matches the lock.

## 🤝 Get involved

- 📖 **Wiki:** a guided tour of the design, the pilot and the integrity checks ([source pages in `docs/wiki/`](docs/wiki/Home.md)).
- 🔁 **Re-run it** and tell us whether it matched: open a *Reproduction report* issue.
- 🐞 Bugs and questions: the [issue templates](../../issues/new/choose). Ideas: [Discussions](../../discussions).
- How to contribute: [`CONTRIBUTING.md`](CONTRIBUTING.md). Conduct: [`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md). Security: [`SECURITY.md`](SECURITY.md).

Every push runs the smoke run and tests on fake data, plus a check that the frozen files still match `prereg/LOCK.json` ([Actions](../../actions)).

---

## 🤖 Use of AI tools

The research questions, hypotheses and design choices are the author's; every judgment call is recorded in [`DECISIONS.md`](DECISIONS.md). The code and draft documents were written with help from an AI assistant (Claude, by Anthropic) under the author's direction and checked by the author. Separately, the study uses AI models as its objects of study.

**Licence.** Code: [AGPL-3.0-only](LICENSE), or a paid [commercial licence](COMMERCIAL.md). Text, figures and data outputs: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). **Version 1.0.1 and earlier stay MIT forever**, including the files locked by the preregistration; details in [`LICENSING.md`](LICENSING.md). Plan version **1.0.1** (2026-11-27).

---

## 1. Install (once)

Python 3.10-3.13. A GPU is strongly recommended for the full run (NVIDIA with 12 GB+; Apple Silicon works but is slower).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Check that everything works (about 1 minute, no downloads)

```bash
python run_study.py smoke
```

This uses fake ECGs and mock learners. Open `runs/<newest>_smoke/REPORT.pdf` (or `.html`). The
numbers mean nothing; it only proves the pipeline runs. An example is in `examples/smoke_run/`.

To repeat the synthetic validation that was done before preregistration (6 fake worlds with known
answers, statistics simulations at full size, a reproducibility re-run and a tamper test; about
1-2 hours on CPU, or `--quick` for about 3 minutes):

```bash
python run_study.py validate
```

The finished validation is in `validation/` (`VALIDATION_REPORT.pdf`).

Run the tests too (they also check that two identical runs give byte-identical results):

```bash
pytest -q
```

## 3. Add your keys (only what you need)

```bash
cp .env.example .env
```

- `HF_TOKEN`: needed for Llama 3.2 and Gemma 2 (gated models). Free at huggingface.co/settings/tokens; also click "accept licence" on each model's page.
- `OPENAI_API_KEY` / `OPENAI_BASE_URL`: only if you switch `experiment_llm.backend` to `openai` (works with vLLM, Ollama, LM Studio or a paid API).

## 4. Preregister and freeze

Steps 1 to 5 were done on 2026-11-27 (version 1.0.1). They are listed so that anyone can see what was done.

1. `prereg/preregistration.md` (the plan) and `prereg/PILOT_DISCLOSURE.md` (what the author saw in the exploratory pilot) were confirmed by the author and frozen. Both files are hashed by `freeze`.
2. `configs/study.yaml` was reviewed. Every value there is part of the preregistration.
3. The learner models are pinned to exact Hugging Face commits (`experiment_llm.revisions`).
4. Check the data against PhysioNet (optional; the run does it anyway): `python run_study.py check-data`
5. Freeze:
   ```bash
   python run_study.py freeze
   ```
   This writes `prereg/LOCK.json` with SHA-256 fingerprints of the prereg, the config and the code.
6. Create the OSF preregistration: paste in `prereg/preregistration.md`, attach `prereg/LOCK.json`,
   `validation/VALIDATION_REPORT.pdf` and the package zip, and put the four printed fingerprints in the
   text. Submit it **before** step 5 below.

## 5. Run the study

```bash
python run_study.py run
```

**On a GPU with 15 GB of memory, such as a Tesla T4, first run `export AI2HUMAN_REUSE_CACHE=0`.** Otherwise the language-model learners run out of memory (ISSUES.md P26). With this setting a lesson is read again for every test. The learners see exactly the same text, but the run takes longer.

It refuses to start without `prereg/LOCK.json`. (`python run_study.py run --exploratory` runs the same
pipeline without a lock and labels everything EXPLORATORY.) The first run downloads PTB-XL (~1.7 GB) and PTB-XL+ into `data/`. If the download fails,
the program prints the URL and where to save the file.

Useful options:

```bash
python run_study.py run --only nets            # Experiment B only
python run_study.py run --only llm             # Experiment A only
python run_study.py run --resume runs/<run_id> # continue after a crash; same seeds, no re-draws
python run_study.py verify runs/<run_id>       # re-hash every output against SHA256SUMS.txt
python run_study.py report runs/<run_id>       # rebuild the reports from a run's files
```

If anything in the config, code or prereg changed after locking, the run stops. You can go on
only by declaring it: `--allow-deviation "reason"`; the reason is printed in the report.

### Run times

Measured in the exploratory pilot on **4 CPU cores, no GPU** (ISSUES.md P21) and in pilot mode on a free **Kaggle GPU (two Tesla T4)**.

| Step | Measured on 4 CPU cores | Full study on the same CPU |
| --- | --- | --- |
| Download, unpack, checksum check | about 5 min | same |
| One teacher (five are trained) | about 5 min | about 25 min for five |
| Experiment B | about 5 s per net | about 6 hours (4,008 nets) |
| Experiment A, Qwen2.5-3B | about 3 min per no-training learner; about 11 min per learner with a lesson | not practical (8,016 learners): use a GPU |

On the Kaggle machine (registered code 1.0.1 with `AI2HUMAN_REUSE_CACHE=0`, 22 December 2026):

| Step | Measured on two Tesla T4 |
| --- | --- |
| Reading the ECGs, five teachers, cues | about 6 min |
| Experiment B | about 2 s per net |
| Experiment A, main run (GPU 0), Qwen2.5-3B | 2.3 min per no-training learner; 4.8 min per learner with a lesson |
| Experiment A, blinded run (GPU 1, at the same time), Qwen2.5-3B | 2.0 min per no-training learner; 4.3 min per learner with a lesson |

At this speed the full study needs about 280 hours on that machine. Llama and Gemma have not been timed yet.

In the main run, a language-model learner with a lesson reads prompts of about 7,100 to 9,300 tokens, depending on the model and the test; the blinded run's prompts are shorter (exact counts: ISSUES.md P31). Memory: about 13 GB of RAM on CPU for a 3B model. Two settings bound memory if needed: `AI2HUMAN_PREFILL_CHUNK` (tokens per chunk, default 1024) and `AI2HUMAN_KV_BUDGET_GB` (default 1.5).

Results are saved after every language-model learner, so an interrupted run loses at most one learner; continue with `--resume`.

### Exploratory pilot (already done once; see `pilot/`)

```bash
python run_study.py run --pilot 30      # 30 learners per group, folds 1-9 only
```

Pilot mode seals the confirmatory test fold (10) and the held-out device, splits folds 1-9 the same way (teacher 1-7, cues 8, tests 9), labels everything EXPLORATORY, and adds self-check C15 (no sealed ECG was used).

## 6. What you get

Everything lands in `runs/<run_id>/`:

| File | What it is |
| --- | --- |
| `REPORT.pdf`, `REPORT.html`, `REPORT.md` | Full results: the short answer, plain-words summary, self-checks, data, teacher, cues, saliency, every hypothesis with CI, d, p, Holm p and MDE, glossary, common questions |
| `checks.json` | Self-checks C1-C17 (each recomputes something a second way; C15 only in pilot mode) |
| `gate_llm*.json`, `leak_scan*.json` | Known-answer gate, collapse flags, prior-knowledge probe; prompt leak scan |
| `figures/` | Accuracy by group and test, cue weights, teacher training curve |
| `analysis_llm.json`, `analysis_llm_blinded.json`, `analysis_nets.json` | Every statistic, machine-readable |
| `learners_*.csv` | One row per learner (your raw "participant" data) |
| `items_llm*.csv` | One row per learner x test item |
| `*_lesson*.txt`, `example_prompts*/` | Exactly what learners were shown (cue, scrambled, neutral; normal and blinded) |
| `cues.json`, `saliency.json` | The extracted cues, stability path, fidelity, saliency |
| `teacher.pt`, `teacher_seed1-4.pt`, `teacher_metrics.json`, `teacher_predictions.csv` | The AI teacher, the four extra teachers used only for the cue consensus, and their outputs |
| `cohort.csv`, `cohort_summary.json`, `panel_features.csv` | Which ECG went where, and why |
| `config_used.yaml`, `run.log` | Exact settings and the full log |
| `manifest.json` | Hashes of config, prereg and code; environment; package versions; timings |
| `SHA256SUMS.txt` | SHA-256 of every output file (`sha256sum -c SHA256SUMS.txt` verifies them) |

## 7. How it works

```
PTB-XL ECGs ──► cohort + splits ──► AI teacher (1D ResNet, folds 1-8)
                                         │ its guesses on fold 9
                                         ▼
                          cue extraction (stability-selected L1 surrogate,
                          consensus of 5 teacher seeds)
                          + saliency check (integrated gradients)
                                         │ 5-8 rules + 6 clearest cases
                    ┌────────────────────┴────────────────────┐
           Experiment A: LM learners                Experiment B: small nets
   none / feedback / cue / scrambled            none / feedback / cue / scrambled
   (1,002 each; main + blinded runs)                  (1,002 each)
                    └──── pre, post, delayed, transfer (fold 10, held-out device) ────┘
                                         ▼
                          preregistered analysis ──► REPORT + hashes
```

Code map: `src/ai2human/` — `data.py` (download/load), `cohort.py` (labels, splits),
`teacher.py`, `cues.py`, `saliency.py`, `prompts.py` (all learner text), `llm_backends.py`,
`exp_llm.py`, `exp_nets.py`, `sampling.py` (per-learner seeds), `analysis.py`, `stats.py`,
`checks.py` (self-checks), `pipeline.py`, `report.py` + `pdf_report.py`, `validate.py` +
`validation_report.py`, `repro.py` (seeds, hashing, manifest). See `DATA_CARD.md` for the data,
`DECISIONS.md` for every design choice, `ISSUES.md` for every problem found, `PROTOCOL.md` for the
step-by-step protocol.

## 8. Rigor built in

- Fixed master seed; each learner's seed comes from `SeedSequence([seed, experiment, group, learner])`.
- Data checked against PhysioNet's own SHA-256 list and published counts.
- Roles are assigned by patient: no patient is in two roles, and no learner sees the same patient twice.
- Teacher, cue extraction and learner tests use separate folds; the transfer device is removed from all of them.
- Cues come from the AI's guesses, not true ages, so they describe the AI.
- Control groups match the cue group on lesson length (neutral lesson) and on number of examples.
- A placebo group (scrambled cues) separates "the AI's content" from "having a lesson".
- Answer letters are exactly balanced in every group and model; response bias is reported.
- Language models must pass a known-answer gate; collapsed models are flagged; a prior-knowledge probe and a blinded-labels run test for memorised ECG facts.
- Every prompt is scanned for leaks (IDs, sex, device, dates).
- Self-checks C1-C17 recompute key results a second way, at the top of every report.
- Cues must be chosen by at least 3 of 5 independently seeded teachers (C16), and the placebo lesson must score 45-55% by itself on the cue fold (C17).
- Every null result is shown with its minimum detectable effect.
- Language-model answers are read as exact next-token probabilities, not sampled text.
- One primary test; secondary tests Holm-corrected; equivalence test if the primary is null.
- Preregistered precondition checks: teacher AUROC ≥ 0.80; pre-test ≤ 0.65 for a "new skill" claim.
- On CPU, identical runs are byte-identical (checked by `pytest` and by the validation). GPU kernels can differ in the last digits.
- Exact versions in `requirements.lock`; a `Dockerfile` builds the same environment.

## 9. How to cite

PATEL, K. S. (2026). *AI-to-learner knowledge transfer: a preregistered computational study on ECG age*
(Version 1.0.1) [Software]. ORCID: https://orcid.org/0009-0008-5261-043X

Machine-readable metadata is in `CITATION.cff` (GitHub shows a "Cite this repository" button for it).
Please also cite the data: Wagner et al. (2020), PTB-XL, *Scientific Data*; Strodthoff et al. (2023), PTB-XL+, *Scientific Data*.
Preregistration: PATEL, K. S. (2026). *Can learners acquire a perceptual skill they never had from AI-derived cues?* OSF Registries. https://doi.org/10.17605/OSF.IO/S8RDX

## 10. Data and model credits

PTB-XL: Wagner et al., *Scientific Data* 2020 (CC BY 4.0). PTB-XL+: Strodthoff et al., *Scientific Data* 2023 (CC BY 4.0).
Learner models keep their own licences (see `prereg/preregistration.md`, section 6).
