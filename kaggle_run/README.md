# 🖥️ How the real test runs, for free

*AI-to-learner knowledge transfer study (ECG age). Author: KEYUR SHAILESHKUMAR PATEL (ORCID https://orcid.org/0009-0008-5261-043X). Conducted independently; not an official Brunel University London project.*

The real (confirmatory) test needs roughly 280 hours on a GPU machine. Kaggle gives every user 30 free hours a week, in sessions of at most 12 hours, so the run is cut into many sessions. **Nothing about the registered study changes:** every session downloads the registered code, checks its fingerprint and starts the registered command. The files in this folder only carry the run from one session to the next.

```
   hourly job on GitHub                 private Kaggle notebook (two Tesla T4)
 ┌────────────────────────┐   starts   ┌───────────────────────────────────────────┐
 │ Has a session ended?   │ ─────────► │ 1 check code, models and data             │
 │ Then start the next one│            │ 2 pick up the run folder (SHA-256 checked)│
 │ and note how many      │ ◄───────── │ 3 train the 5 teachers again: identical?  │
 │ learners are finished  │   counts   │ 4 go on with the learners                 │
 └───────────┬────────────┘   only     │ 5 stop after a saved learner, pack, hash  │
             ▼                         └───────────────────────────────────────────┘
   live progress on the results page
```

## 🔒 What keeps it honest

- **It waits for the author.** Without the file `AUTHOR_GO.md` nothing starts and the sealed data stay sealed.
- **No peeking.** The registered plan allows no look at results before the end. Only the *number* of finished learners is read, logged and shown, never a score.
- **Everything is checked before any ECG is opened:** the code against `prereg/LOCK.json`, every file of the three learner models against its public fingerprint (`models.json`), then PTB-XL against PhysioNet's own hashes. One wrong byte stops the session.
- **Same teachers, same cues.** Each session trains the five AI teachers again from the same seeds. If the teachers or the cues are not bit-for-bit those of session 1, the session stops.
- **A public trail.** After every session the SHA-256 of its saved data goes to the public branch [`run-log`](../../../tree/run-log), and the next session accepts only exactly that data.
- **Same settings from start to end.** If the learner settings change during the run, it stops.
- **Nothing gets lost.** The two notebooks take turns, and the one that holds the last good data is never started before the other one has newer data. After a crash the run goes on from the last saved learner. After three failed sessions in a row it stops, and a person has to look.

## ⚙️ Settings used for the run (`run_settings.json`)

| Setting | Value | Why |
| --- | --- | --- |
| `AI2HUMAN_REUSE_CACHE` | `0` | Documented in the registered version. Each prompt is read in full, which avoids the memory fault of [ISSUES.md](../ISSUES.md) P26. |
| `AI2HUMAN_KV_BUDGET_GB` | `2.0` | Documented in the registered version (default 1.5). Memory for copies of a prompt: sets how many test questions are answered at once on a 15 GB GPU. |
| Second GPU | on | GPU 0 runs the registered command. GPU 1 computes the learners who see hidden measurement names at the same time, with the same registered function, seeds and settings. In the pilot both ways gave exactly the same answers. |

## ⏸️ Pause it, or give it fewer hours

- **Pause:** on GitHub, open Actions, then *kaggle-run*, and choose *Disable workflow* in the menu. A session that is already running ends normally. Choose *Enable workflow* to go on; nothing is lost.
- **Fewer hours:** `weekly_hours` in `run_settings.json` is the most this study takes from the 30 free hours each week. This number may change during the run, because it does not touch the learners.

## 📁 Files

| File | What it does |
| --- | --- |
| `session.py` | One Kaggle session, from the checks to the packed run folder |
| `drive.py` | One small step: is a session running, has it ended (it reads one closing line from the session's log), start the next one |
| `run_settings.json` | The settings above, hours per session and per week, planned numbers of learners |
| `models.json`, `model_files.py` | The files of the three registered models with their public fingerprints, and the script that wrote the list |
| `upload_models.py` | Puts the two licence-gated models into *private* datasets of the author, after checking every file against `models.json` |
| `tests/` | A whole pretend run (no account needed), and rehearsals with fake learners: stop, resume, damaged files |

## 🔁 Run it yourself

You need a Kaggle account with free GPU hours, and a Hugging Face account that has accepted the licences of [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and [Gemma 2 2B](https://huggingface.co/google/gemma-2-2b-it). Change the account name in `drive.py`, `upload_models.py` and `run_settings.json`, put a Hugging Face token of type "Read" into the environment variable `HF_TOKEN`, then:

```bash
pip install kaggle==2.2.5 kagglesdk==0.1.39
python kaggle_run/upload_models.py upload                 # once: both models as private datasets, every file checked
python kaggle_run/drive.py pilot --log my-log             # call again until it says "finished"
python kaggle_run/drive.py pilot --log my-log --keep my-run      # then download the run folder and check it
```

You can also try Kaggle's own copies of [Llama 3.2](https://www.kaggle.com/models/metaresearch/llama-3.2) and [Gemma 2](https://www.kaggle.com/models/google/gemma-2), if Kaggle gives you access: leave the dataset out of `run_settings.json`. Their files are checked in the same way, and a copy with one different byte is refused.

`pilot` uses folds 1-9 only. The hourly job is [`.github/workflows/kaggle-run.yml`](../.github/workflows/kaggle-run.yml).
