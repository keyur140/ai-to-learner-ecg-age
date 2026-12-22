"""Rehearses the whole Kaggle run on this computer with FAKE learners, on folds 1-9 only (pilot mode, sealed data stay sealed).

    python kaggle_run/tests/rehearse.py <folder with PTB-XL and PTB-XL+>      about 5 minutes on 4 CPU cores

One run without a stop is compared with one that is stopped twice and resumed; then a wrong and an unexpected run folder
must be refused. The fake learners' scores mean nothing; what counts is that no learner is lost, repeated or changed.
"""
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import yaml

ROOT, DATA = Path(__file__).resolve().parents[2], Path(sys.argv[1]).resolve()
TMP = Path(tempfile.mkdtemp(prefix="rehearsal_"))
commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
lock = json.loads((ROOT / "prereg/LOCK.json").read_text())

c = yaml.safe_load((ROOT / "configs/study.yaml").read_text())          # the registered settings, made small and fake
c["teacher"].update(channels=8, blocks=1, epochs=1)
c["cues"].update(stability_bootstraps=5, n_teacher_seeds=2, consensus_min=1)
c["saliency"].update(n_ecgs=8, ig_steps=2)
c["experiment_llm"].update(backend="mock", checkpoint_seconds=2, models=["fake-1", "fake-2", "fake-3"])
c["analysis"].update(bootstrap=200)
(TMP / "small.yaml").write_text(yaml.safe_dump(c, sort_keys=False))


def session(name, before=None, **settings):
    d = TMP / name
    (d / "in").mkdir(parents=True)
    if before:
        (d / "in" / "state.bin").write_bytes((TMP / before / "out" / "state.bin").read_bytes())
    s = {"mode": "pilot", "pilot_n": 300, "budget_hours": 1, "commit": commit, "code_digest": lock["code_digest"][:16],
         "extra_args": ["--config", str(TMP / "small.yaml"), "--only", "llm"], **settings}
    env = {**os.environ, "AI2HUMAN_SESSION_SETTINGS": json.dumps(s), "AI2HUMAN_OUT": str(d / "out"), "AI2HUMAN_INPUT": str(d / "in"),
           "AI2HUMAN_BASE": str(d / "base"), "AI2HUMAN_LOCAL_REPO": str(ROOT), "AI2HUMAN_LOCAL_DATA": str(DATA), "OMP_NUM_THREADS": "2"}
    r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "kaggle_run/session.py")], env=env, capture_output=True, text=True)
    st = json.loads((d / "out" / "session_status.json").read_text())
    line = json.loads(r.stdout.rstrip().splitlines()[-1].removeprefix("DRIVER "))          # what drive.py reads from the log
    packed = d / "out" / "state_sha256.txt"
    assert line["state_sha256"] == (packed.read_text().split()[0] if packed.exists() else None)
    assert all(line[k] == st.get(k) for k in ("ok", "again", "finished", "seconds", "progress"))
    print(f"{name}: {st['result'].splitlines()[0]} | {st.get('progress')}", flush=True)
    return st


def saved(name):
    return (TMP / name / "out" / "state_sha256.txt").read_text().split()[0]


def table(name, f):
    with tarfile.open(TMP / name / "out" / "state.bin") as t:
        return pd.read_csv(io.BytesIO(t.extractfile(f"run/{f}.csv").read()))


with ThreadPoolExecutor(2) as ex:
    whole = ex.submit(session, "whole")
    session("part1", budget_hours=0.0072)
    session("part2", "part1", budget_hours=0.0072, expect_state=saved("part1"))
    last = session("part3", "part2", expect_state=saved("part2"))
    assert whole.result()["finished"] and last["finished"]
for f, key in (("items_llm", ["condition", "learner", "test", "row", "label"]), ("learners_llm", ["condition", "learner", "model", "older_is_A"])):
    for tag in ("", "_blinded"):
        a, b = (table(n, f + tag)[key].sort_values(key).reset_index(drop=True) for n in ("whole", "part3"))
        assert a.equals(b) and not b.duplicated().any(), f + tag
        print(f"{f + tag}: {len(b):,} rows, the same with and without stops, none twice")
assert "not the expected one" in session("refuse1", "part1", expect_state="0" * 64)["result"]
assert "told to start a new one" in session("refuse2", "part1")["result"]
print("rehearsal passed")
