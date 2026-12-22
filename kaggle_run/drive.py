# AI-to-learner knowledge transfer study (ECG age): moves the run on free Kaggle GPUs forward.
# Author: KEYUR SHAILESHKUMAR PATEL (ORCID: https://orcid.org/0009-0008-5261-043X)
# Conducted independently; not an official Brunel University London project.
"""One small step per call; safe to call as often as you like (a scheduled GitHub job does it every hour).

    python kaggle_run/drive.py pilot         --log <folder>     test runs on folds 1-9, sealed data stay sealed
    python kaggle_run/drive.py confirmatory  --log <folder>     the registered run; does nothing without kaggle_run/AUTHOR_GO.md

If a session is running, it says so. If one has ended, it reads the session's small files and starts the next one,
which mounts the run folder of the last session and accepts only exactly that one (SHA-256). Two private notebooks take
turns, because a notebook can read the finished files of the other one. <folder> keeps driver.json (where the run is) and
progress.json (public: learner COUNTS, times and fingerprints; the plan allows no interim look at outcomes).
Exit code 0: fine, or waiting (no free GPU, weekly hours used up, too many requests). Exit code 5: a person has to look.
"""
import argparse
import datetime as dt
import hashlib
import json
import pprint
import re
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
USER = "keyurpatel26"
UTC = dt.timezone.utc

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["pilot", "confirmatory"])
ap.add_argument("--log", required=True, type=Path, help="folder with driver.json and progress.json")
ap.add_argument("--keep", type=Path, help="also download everything a session leaves, run folder included, to this folder")
A = ap.parse_args()


class Wait(Exception):
    """Nothing is wrong, but nothing can be done right now."""


class Look(Exception):
    """A person has to look."""


def now():
    return dt.datetime.now(UTC)


def stamp(t=None):
    return (t or now()).strftime("%Y-%m-%dT%H:%M:%SZ")


def say(msg):
    print(f"{stamp()} {msg}", flush=True)


def notebook(n):
    return f"ai2human-{A.mode}" + ("" if n % 2 else "-b")


SAVED = ("step", "sessions", "expect_state", "reference", "session_settings_sha256", "history")


def load():
    """Where the run is (driver.json) plus the fixed settings (run_settings.json)."""
    f = A.log / "driver.json"
    d = {"step": "push", "sessions": 0, "expect_state": None, "reference": None, "session_settings_sha256": None, "history": [],
         **(json.loads(f.read_text()) if f.exists() else {}), **json.loads((HERE / "run_settings.json").read_text())[A.mode]}
    sha = hashlib.sha256(json.dumps(d["session"], sort_keys=True).encode()).hexdigest()
    if d["sessions"] and d["session_settings_sha256"] != sha:
        raise Look("the learner settings in run_settings.json changed during the run; they must stay as in session 1")
    d["session_settings_sha256"] = sha
    return d


def save(d, message):
    """Writes where the run is, and the public progress file."""
    A.log.mkdir(parents=True, exist_ok=True)
    (A.log / "driver.json").write_text(json.dumps({k: d[k] for k in SAVED}, indent=2) + "\n")
    last = next((h for h in reversed(d["history"]) if h.get("learners")), {})
    (A.log / "progress.json").write_text(json.dumps({
        "_note": "Only learner counts, times and fingerprints. The plan allows no look at results before the run has ended.",
        "mode": A.mode, "step": d["step"], "message": message, "updated_utc": stamp(), "learners_planned": d["planned"],
        "learners_done": last.get("learners", {}), "gpu_hours": round(sum(h.get("hours") or 0 for h in d["history"]), 2),
        "teachers_and_cues": d.get("reference"), "sessions": d["history"]}, indent=2) + "\n")
    say(message)


# ------------------------------------------------------------------ Kaggle
def cli(*cmd):
    r = subprocess.run(["kaggle", *map(str, cmd)], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if "429" in out and "Too Many" in out:
        raise Wait("Kaggle asks for fewer requests (all projects of the account share one limit)")
    return r.returncode, out


def running(n):
    return bool(re.search(r"running|queued", cli("kernels", "status", f"{USER}/{notebook(n)}")[1], re.I))


def session_files(n):
    """[(name, url)] and the log of the last session of a notebook, in one request."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    from requests.exceptions import HTTPError
    api = KaggleApi()
    api.authenticate()
    with api.build_kaggle_client() as k:
        r = ApiListKernelSessionOutputRequest()
        r.user_name, r.kernel_slug = USER, notebook(n)
        api._set_paging(r, 200, None)
        try:
            x = k.kernels.kernels_api_client.list_kernel_session_output(r)
        except HTTPError as e:
            if e.response is not None and e.response.status_code == 429:
                raise Wait("Kaggle asks for fewer requests (all projects of the account share one limit)") from None
            raise
    return {f.file_name: f.url for f in x.files or []}, x.log or ""


def fetch(url, dest):
    import requests
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for b in r.iter_content(1 << 20):
                f.write(b)


def collect(d):
    """Reads what the ended session left behind and decides what comes next."""
    n = d["sessions"]
    files, log = session_files(n)
    folder = (A.keep / f"{A.mode}_session_{n:03d}") if A.keep else Path(tempfile.mkdtemp())
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in files.items():
        if A.keep or name in ("session_status.json", "state_meta.json", "state_sha256.txt"):
            fetch(url, folder / Path(name).name)
    h = d["history"][-1]
    if "session_status.json" not in files:
        d["step"] = "look"
        h.update(result="no status file")
        save(d, f"session {n} left no status file")
        raise Look(f"end of the session's log:\n{log[-1500:]}")
    st = json.loads((folder / "session_status.json").read_text())
    p = st.get("progress") or {}
    done = {"nets": p.get("nets", 0), "llm": p.get("llm", 0), "llm_blinded": max(p.get("llm_blinded", 0), p.get("llm_blinded_helper", 0))}
    h.update(hours=round(st["seconds"] / 3600, 2), result=st["result"].splitlines()[0][:200], learners=done if p else None,
             gpu_memory_max_mib=st.get("gpu_memory_max_mib"))
    if "state.bin" in files:
        h["run_folder_sha256"] = d["expect_state"] = (folder / "state_sha256.txt").read_text().split()[0]
        d["reference"] = json.loads((folder / "state_meta.json").read_text()).get("reference")
    d["step"] = "finished" if st.get("finished") else "push" if st.get("ok") else "look"
    save(d, f"session {n} ended after {h['hours']} h: {h['result']} | learners saved {h['learners']}")
    if d["step"] == "look":
        raise Look(st["result"])


# ------------------------------------------------------------------ hours
def hours_free(d):
    """Hours the next session may use: the session limit, this run's own weekly share, and what Kaggle has left."""
    t = now()
    week = (t - dt.timedelta(days=(t.weekday() - 5) % 7)).replace(hour=0, minute=0, second=0, microsecond=0)   # Saturday
    used = sum(h.get("hours") or 0 for h in d["history"] if h["started_utc"] >= stamp(week))
    free = min(d["session_hours"], d["weekly_hours"] - used)
    out = subprocess.run(["kaggle", "quota"], capture_output=True, text=True).stdout                    # may fail: fine
    m = re.search(r"GPU\s+[\d.]+h\s+([\d.]+)h", out)
    if m:
        free = min(free, float(m.group(1)) - 0.8)        # setup and packing come on top of the working time
    return round(free, 2)


def push(d):
    n = d["sessions"] + 1
    hours = hours_free(d)
    if hours < min(1.5, d["session_hours"]):
        raise Wait(f"only {max(hours, 0)} GPU hours left for this study this week")
    src = (HERE / "session.py").read_text()
    a, b = src.index("SETTINGS = {"), src.index('if os.environ.get("AI2HUMAN_SESSION_SETTINGS")')
    ns = {}
    exec(src[a:b], ns)
    final = {**ns["SETTINGS"], **d["session"], "mode": A.mode, "budget_hours": hours, "expect_state": d["expect_state"],
             "models": json.loads((HERE / "models.json").read_text())}
    k = Path(tempfile.mkdtemp())
    (k / "session.py").write_text(src[:a] + "SETTINGS = " + pprint.pformat(final, sort_dicts=False, width=110) + "\n" + src[b:])
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{notebook(n)}", "title": notebook(n).replace("-", " "), "code_file": "session.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True, "competition_sources": [],
        "kernel_sources": [f"{USER}/{notebook(n - 1)}"] if d["expect_state"] else [], "dataset_sources": d["datasets"]}, indent=1))
    if n > 1 and running(n):
        d["step"] = "look"
        save(d, "a session is running that this log does not know")
        raise Look("not starting another one")
    rc, out = cli("kernels", "push", "-p", k, "--accelerator", "NvidiaTeslaT4")
    if rc or "error" in out.lower() or "successfully pushed" not in out:
        raise Wait(f"session {n} not started: {out[-200:]}")
    d["sessions"], d["step"] = n, "running"
    d["history"].append({"session": n, "notebook": notebook(n), "started_utc": stamp(), "working_hours_allowed": hours})
    save(d, f"session {n} started, up to {hours} h")
    if "not valid" in out:
        say(out[-400:])


def main():
    d = load()
    if d["step"] == "finished":
        return say("the run is finished")
    if A.mode == "confirmatory" and not (HERE / "AUTHOR_GO.md").exists():
        return say("waiting for the author's go; nothing was started and no sealed data were opened")
    if d["step"] == "look":
        raise Look("stopped after a problem; after it is solved, set step to push in driver.json")
    if d["step"] == "running":
        if running(d["sessions"]):
            return say(f"session {d['sessions']} is running")
        collect(d)
    if d["step"] == "push":
        push(d)


if __name__ == "__main__":
    try:
        main()
    except Wait as e:
        say(f"waiting: {e}")
    except Look as e:
        say(f"NEEDS A LOOK: {e}")
        sys.exit(5)
