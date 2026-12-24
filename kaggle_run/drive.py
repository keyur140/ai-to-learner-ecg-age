# AI-to-learner knowledge transfer study (ECG age): moves the run on free Kaggle GPUs forward.
# Author: KEYUR SHAILESHKUMAR PATEL (ORCID: https://orcid.org/0009-0008-5261-043X)
# Conducted independently; not an official Brunel University London project.
"""One small step per call; safe to call as often as you like (a scheduled GitHub job does it every hour).

    python kaggle_run/drive.py pilot         --log <folder>     test runs on folds 1-9, sealed data stay sealed
    python kaggle_run/drive.py confirmatory  --log <folder>     the registered run; does nothing without kaggle_run/AUTHOR_GO.md

If a session is running, it says so. If one has ended, it reads the closing line of the session's log and starts the next
one, which mounts the run folder of the last good session and accepts only exactly that one (SHA-256). Two private
notebooks take turns, because a notebook can read the finished files of the other one; the one that holds the last good
run folder is never started before the other one has a newer one. After a passing problem (a crash, no network) the
session is started again, at most twice in a row. <folder> keeps driver.json (where the run is) and progress.json (public:
learner COUNTS, times and fingerprints; the plan allows no interim look at outcomes).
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
ap.add_argument("--keep", type=Path, help="when the run is finished: download its run folder to this folder")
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


def next_notebook(d):
    """The one of the two notebooks that does not hold the last good run folder."""
    a = f"ai2human-{A.mode}"
    return a + "-b" if d["state_in"] == a else a


START = {"step": "push", "sessions": 0, "state_in": None, "expect_state": None, "reference": None, "failures_in_a_row": 0,
         "session_settings_sha256": None, "history": []}


def load():
    """Where the run is (driver.json) plus the fixed settings (run_settings.json)."""
    f = A.log / "driver.json"
    d = {**START, **(json.loads(f.read_text()) if f.exists() else {}), **json.loads((HERE / "run_settings.json").read_text())[A.mode]}
    sha = hashlib.sha256(json.dumps(d["session"], sort_keys=True).encode()).hexdigest()
    if d["sessions"] and d["session_settings_sha256"] != sha:
        raise Look("the learner settings in run_settings.json changed during the run; they must stay as in session 1")
    d["session_settings_sha256"] = sha
    return d


def save(d, message):
    """Writes where the run is, and the public progress file."""
    A.log.mkdir(parents=True, exist_ok=True)
    (A.log / "driver.json").write_text(json.dumps({k: d[k] for k in START}, indent=2) + "\n")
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
        raise Wait("Kaggle asks for fewer requests right now")
    return r.returncode, out


def running(name):
    return bool(re.search(r"running|queued", cli("kernels", "status", f"{USER}/{name}")[1], re.I))


def ask(what, name):
    """One request about a notebook's last session, with the official client. what: "log" or "files"."""
    from kaggle.api.kaggle_api_extended import KaggleApi
    from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
    from requests.exceptions import HTTPError
    api = KaggleApi()
    api.authenticate()
    try:
        if what == "log":
            return list(api.kernels_logs_stream(f"{USER}/{name}"))
        with api.build_kaggle_client() as k:
            r = ApiListKernelSessionOutputRequest()
            r.user_name, r.kernel_slug = USER, name
            api._set_paging(r, 200, None)
            return {f.file_name: f.url for f in k.kernels.kernels_api_client.list_kernel_session_output(r).files or []}
    except HTTPError as e:
        code = e.response.status_code if e.response is not None else 0
        if code == 429:
            raise Wait("Kaggle asks for fewer requests right now") from None
        if code == 404 and what == "log":
            return []
        raise


def closing_line(h):
    """What the ended session says about itself: the last line of its log that starts with DRIVER. The log is enough;
    listing the session's files would use a call that Kaggle sometimes refuses for hours (too many requests)."""
    events = ask("log", h["notebook"])
    text = "".join(e.get("data") or "" for e in events if e.get("stream_name") != "stderr")
    lines = [x for x in text.splitlines() if x.startswith("DRIVER ")]
    if lines:
        return json.loads(lines[-1][len("DRIVER "):])
    age = (now() - dt.datetime.strptime(h["started_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)).total_seconds()
    if not text.strip() and age < 14 * 3600:
        raise Wait("the log of the last session is not there yet")
    return {"ok": False, "again": True, "result": "the session was cut off: its log has no closing line",
            "seconds": max([float(e.get("time") or 0) for e in events] or [0]) or min(age, 12 * 3600)}


def collect(d):
    """Reads what the ended session says and decides what comes next."""
    n, h = d["sessions"], d["history"][-1]
    st = closing_line(h)
    p = st.get("progress") or {}
    done = {"nets": p.get("nets", 0), "llm": p.get("llm", 0), "llm_blinded": max(p.get("llm_blinded", 0), p.get("llm_blinded_helper", 0))}
    saved = bool(st.get("state_sha256"))                 # without a saved run folder, the learners of this session are gone
    h.update(hours=round(st["seconds"] / 3600, 2), result=st["result"], learners=done if saved else None,
             gpu_memory_max_mib=st.get("gpu_memory_max_mib"))
    if saved:
        h["run_folder_sha256"] = d["expect_state"] = st["state_sha256"]
        d["state_in"], d["reference"] = h["notebook"], st["reference"]
    d["failures_in_a_row"] = 0 if st["ok"] else d["failures_in_a_row"] + 1
    d["step"] = ("finished" if st["ok"] and st.get("finished") else "push" if st["ok"] or (st.get("again") and d["failures_in_a_row"] < 3)
                 else "look")
    save(d, f"session {n} ended after {h['hours']} h: {h['result']} | learners saved {h['learners']}")
    if d["step"] == "look":
        raise Look(st["result"])


def download(d):
    """The run folder of the finished run, checked against its fingerprint."""
    import requests
    A.keep.mkdir(parents=True, exist_ok=True)
    f = A.keep / "state.bin"
    if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != d["expect_state"]:
        for name, url in ask("files", d["state_in"]).items():
            r = requests.get(url, timeout=600)
            r.raise_for_status()
            (A.keep / Path(name).name).write_bytes(r.content)
        if hashlib.sha256(f.read_bytes()).hexdigest() != d["expect_state"]:
            raise Look("the downloaded run folder does not have the fingerprint in driver.json")
    say(f"run folder downloaded and checked: {f} (a .tar.gz archive), SHA-256 {d['expect_state']}")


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
    n, name = d["sessions"] + 1, next_notebook(d)
    hours = hours_free(d)
    if hours < min(1.5, d["session_hours"]):
        raise Wait(f"only {max(hours, 0)} GPU hours left for this study this week")
    src = (HERE / "session.py").read_text()
    a, b = src.index("SETTINGS = {"), src.index('if os.environ.get("AI2HUMAN_SESSION_SETTINGS")')
    ns = {}
    exec(src[a:b], ns)
    models = json.loads((HERE / "models.json").read_text())
    final = {**ns["SETTINGS"], **d["session"], "mode": A.mode, "budget_hours": hours, "expect_state": d["expect_state"],
             "models": models}
    own = {x.rsplit("-", 1)[-1] + "__" for x in d["datasets"]}        # models in the author's private datasets; the others: Kaggle's copy
    k = Path(tempfile.mkdtemp())
    (k / "session.py").write_text(src[:a] + "SETTINGS = " + pprint.pformat(final, sort_dicts=False, width=110) + "\n" + src[b:])
    (k / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{name}", "title": name.replace("-", " "), "code_file": "session.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True, "competition_sources": [],
        "kernel_sources": [f"{USER}/{d['state_in']}"] if d["state_in"] else [], "dataset_sources": d["datasets"],
        "model_sources": [m["kaggle_model"] for m in models.values() if m["kaggle_model"] and m["prefix"] not in own]}, indent=1))
    if running(name):
        d["step"] = "look"
        save(d, "a session is running that this log does not know")
        raise Look("not starting another one")
    rc, out = cli("kernels", "push", "-p", k, "--accelerator", "NvidiaTeslaT4")
    if rc or "error" in out.lower() or "successfully pushed" not in out:
        raise Wait(f"session {n} not started: {out[-200:]}")
    d["sessions"], d["step"] = n, "running"
    d["history"].append({"session": n, "notebook": name, "started_utc": stamp(), "working_hours_allowed": hours})
    save(d, f"session {n} started, up to {hours} h")
    if "not valid" in out:
        say(out[-400:])


def main():
    d = load()
    if d["step"] == "finished":
        return download(d) if A.keep else say("the run is finished")
    if A.mode == "confirmatory" and not (HERE / "AUTHOR_GO.md").exists():
        return say("waiting for the author's go; nothing was started and no sealed data were opened")
    if d["step"] == "look":
        raise Look("stopped after a problem; after it is solved, set step to push and failures_in_a_row to 0 in driver.json")
    if d["step"] == "running":
        if running(d["history"][-1]["notebook"]):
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
