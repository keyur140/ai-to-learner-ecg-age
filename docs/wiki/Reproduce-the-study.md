# Reproduce the study

## Install
```bash
git clone https://github.com/keyur140/ai-to-learner-ecg-age
cd ai-to-learner-ecg-age
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock        # exact versions; GPU users install their CUDA torch first
```
Or use Docker: `docker build -t ai2human . && docker run --rm ai2human`.

## Check that everything works (fake data, a few minutes on CPU)
```bash
python run_study.py smoke      # fake ECGs and mock learners; all 16 self-checks should pass
pytest -q                      # 15 tests, including byte-identical repeat runs
```
The same two commands run automatically on every change ([Actions tab](https://github.com/keyur140/ai-to-learner-ecg-age/actions)). The `lock` job checks that the frozen files still match `prereg/LOCK.json`.

## Repeat the synthetic validation
```bash
python run_study.py validate --quick   # about 3 minutes
python run_study.py validate           # full: 6 fake worlds plus power simulations, about 1 hour on CPU
```

## The confirmatory run (needs a GPU)
```bash
python run_study.py check-data   # downloads PTB-XL and PTB-XL+ and checks PhysioNet's SHA-256 list
export AI2HUMAN_REUSE_CACHE=0    # needed on a 15 GB GPU such as a Tesla T4
python run_study.py run          # refuses to start if anything locked has changed
```
For Llama 3.2 and Gemma 2, set `HF_TOKEN` and accept each model's licence on Hugging Face.

## Check any published run
```bash
python run_study.py verify runs/<run_id>     # re-hashes every output file
```

## Check the registered package
Download `ai2human_v1.0.1.zip` from [OSF](https://osf.io/s8rdx/files/osfstorage) (it's in the folder *Archive of OSF Storage*). Its SHA-256 is `9496c42a139339d01c22d86602c023fea53eb434ab2e3c6ed3efe18c610356be`. After unzipping, run `sha256sum -c PACKAGE_SHA256SUMS.txt`.
