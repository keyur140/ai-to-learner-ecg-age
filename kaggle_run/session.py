# AI-to-learner knowledge transfer study (ECG age): one resumable Kaggle session.
# Author: KEYUR SHAILESHKUMAR PATEL (ORCID: https://orcid.org/0009-0008-5261-043X)
# Conducted independently; not an official Brunel University London project.
#
# The study code is NOT in this file. This file only fetches the registered code at a fixed commit, checks
# its fingerprint, runs the registered command (python run_study.py run, plus --resume from session 2 on)
# and carries the run folder from one Kaggle session to the next.
#
# One session:
#   1. checks: two T4 GPUs, code fingerprint, every learner model file against its public fingerprint
#      (nothing is opened before that). The two licence-gated models are attached to the notebook: Kaggle's own copies,
#      or private datasets of the author
#   2. restores the run folder of the previous session
#   3. GPU 0 runs the registered command. GPU 1 (optional helper) computes the blinded-label learners with the
#      same registered function, seeds and settings, so both runs move forward at the same time
#   4. stops at once if the teachers or cues are not identical to session 1
#   5. stops right after a saved learner when the time is up, checks the saved files, packs the run folder
#
# Only learner COUNTS are printed. The plan allows no interim look at outcomes.
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import traceback
from pathlib import Path

SETTINGS = {
    "mode": "pilot",             # pilot = folds 1-9 only, sealed data stay sealed; confirmatory = the registered run
    "pilot_n": 3,                # learners per group in pilot mode (3 = one per learner model)
    "budget_hours": 11.0,        # stop at the first saved learner after this
    "commit": "5b0765286dd61a2159895e8d2bb58b773b7f16ee",   # tag v1.0.1, the registered code
    "code_digest": "7c4ea7200b3661db",                       # first 16 characters, from prereg/LOCK.json
    "second_gpu": True,          # helper on GPU 1
    "compare_helper": False,     # pilot test: GPU 0 computes the blinded learners too, then both are compared
    "env": {"AI2HUMAN_REUSE_CACHE": "0", "AI2HUMAN_KV_BUDGET_GB": "3.2"},   # documented memory settings
    "expect_state": None,        # SHA-256 of the previous session's state file; None = first session
    "models": {},                # model files with their public fingerprints (models.json, written by model_files.py)
    "extra_args": [],            # local test only
}
if os.environ.get("AI2HUMAN_SESSION_SETTINGS"):   # local test only
    SETTINGS.update(json.loads(os.environ["AI2HUMAN_SESSION_SETTINGS"]))

T0 = time.time()
OUT = Path(os.environ.get("AI2HUMAN_OUT", "/kaggle/working"))        # a handful of small files only
INPUT = Path(os.environ.get("AI2HUMAN_INPUT", "/kaggle/input"))
BASE = Path(os.environ.get("AI2HUMAN_BASE", "/tmp/ai2human"))        # code, data, run folder (not kept)
LOCAL_TEST = bool(os.environ.get("AI2HUMAN_LOCAL_REPO"))
REPO, GOOD, SIDE, HF = BASE / "repo", BASE / "good", BASE / "side", BASE / "hf"
PY = sys.executable
PILOT = SETTINGS["mode"] == "pilot"
STATUS = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "settings": SETTINGS, "events": []}
RUNS = ("nets", "llm", "llm_blinded")


class Stop(Exception):
    """Ends the session with a plain message. ok=False: something went wrong. again=True: it may be a passing problem
    (network, wrong GPU type, a crash), so the driver may try once more before a person has to look."""

    def __init__(self, msg, ok=False, again=False):
        super().__init__(msg)
        self.ok, self.again = ok, again


def note(msg):
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)
    STATUS["events"].append(f"{time.time() - T0:.0f}s {msg}")
    (OUT / "session_status.json").write_text(json.dumps(STATUS, indent=2))


def sh(cmd):
    note("+ " + cmd)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode:
        raise Stop(f"command failed (exit {r.returncode}): {cmd}\n{(r.stdout + r.stderr)[-1500:]}", again=True)
    return r.stdout.strip()


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------ 1. checks before anything is opened
def check_gpus():
    if LOCAL_TEST:
        return
    names = [x.strip() for x in sh("nvidia-smi --query-gpu=name --format=csv,noheader").splitlines()]
    note(f"GPUs: {names}")
    if len(names) < 2 or any("T4" not in n for n in names):
        raise Stop(f"needs two Tesla T4 GPUs (the teachers must be identical in every session), got {names}", again=True)


def get_code():
    if LOCAL_TEST:
        sh(f"git clone -q {os.environ['AI2HUMAN_LOCAL_REPO']} {REPO}")
    else:
        sh(f"git clone -q https://github.com/keyur140/ai-to-learner-ecg-age {REPO}")
    sh(f"git -C {REPO} checkout -q {SETTINGS['commit']}")
    os.chdir(REPO)
    if LOCAL_TEST:
        os.symlink(os.environ["AI2HUMAN_LOCAL_DATA"], REPO / "data")
    lock = json.loads(Path("prereg/LOCK.json").read_text())
    if not lock["code_digest"].startswith(SETTINGS["code_digest"]):
        raise Stop("prereg/LOCK.json has another code fingerprint than expected")
    STATUS["code"] = {"commit": SETTINGS["commit"], "version": lock["version"], "code_digest": lock["code_digest"]}
    if not LOCAL_TEST:
        sh(f"{PY} -m pip install -q -r requirements.lock")
        # Kaggle ships torchvision/torchaudio built for another torch; unused here, and transformers breaks on them
        sh(f"{PY} -m pip uninstall -y -q torchvision torchaudio")
        (OUT / "pip_freeze.txt").write_text(sh(f"{PY} -m pip freeze"))
    # the study's own check: is every locked file unchanged?
    status = sh(f"{PY} -c \"import run_study as r; print(r.prereg_status('run', None, False)[0])\"").splitlines()[-1]
    note(f"software {lock['version']}: {status}")
    STATUS["code"]["lock_status"] = status


def get_data():
    """Downloads PTB-XL and checks every file against PhysioNet's own hashes with the study's own command.
    PhysioNet sometimes answers with an error for a moment, so this is tried several times."""
    for k in range(8):
        r = subprocess.run([PY, "run_study.py", "check-data"], capture_output=True, text=True)
        tail = (r.stdout + r.stderr).strip()[-400:]
        if r.returncode == 0:
            note("PTB-XL and PTB-XL+ downloaded and checked")
            return
        note(f"data download, try {k + 1} failed: {tail[:200]}")
        time.sleep(1 if LOCAL_TEST else min(60 * (k + 1), 300))
    raise Stop(f"the ECG data could not be downloaded or checked:\n{tail}", again=True)


def same_file(p, want):
    """Fingerprint as Hugging Face publishes it: SHA-256 for large files, git blob SHA-1 for small ones."""
    if len(want) == 64:
        return sha(p) == want
    data = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == want


def prepare_model(m, spec):
    """Puts the registered files of one learner model where the study's loader looks for them (the normal Hugging Face
    download folder) and checks every file. Returns None, or what is wrong."""
    folder = HF / "hub" / ("models--" + m.replace("/", "--")) / "snapshots" / spec["revision"]
    if spec["prefix"]:                                      # licence-gated: attached to the notebook
        folder.mkdir(parents=True, exist_ok=True)
        here = spec["kaggle_model"].split("/", 1)[1]        # part of the path under which Kaggle attaches its own copy
        for name, want in spec["files"].items():
            found = [p for p in sorted(INPUT.rglob("*" + name)) if p.name == spec["prefix"] + name
                     or p.name == name and here in p.as_posix()] if INPUT.exists() else []
            src = next((p for p in found if same_file(p, want)), None)
            if src is None:
                return f"{name} " + ("differs from the registered revision" if found else "is not attached")
            (folder / name).unlink(missing_ok=True)
            os.symlink(src, folder / name)
        return None
    else:                                                   # open: straight from Hugging Face
        code = ("import sys; from huggingface_hub import snapshot_download as d; "
                "d(sys.argv[1], revision=sys.argv[2], allow_patterns=sys.argv[3:])")
        for k in range(6):
            r = subprocess.run([PY, "-c", code, m, spec["revision"], *spec["files"]], capture_output=True, text=True,
                               env={**os.environ, "HF_HOME": str(HF), "HF_HUB_OFFLINE": "0"})
            if r.returncode == 0:
                break
            note(f"download of {m}, try {k + 1} failed: {r.stderr.strip()[-200:]}")
            time.sleep(1 if LOCAL_TEST else 60 * (k + 1))
        else:
            return "download failed"
    wrong = [n for n, want in spec["files"].items() if not same_file(folder / n, want)]
    return f"files differ from the registered revision: {wrong}" if wrong else None


def usable_models():
    """Which registered learner models are here, complete and byte-identical to their registered revision?
    From then on everything works offline, so no other file can slip in."""
    import yaml
    ec = yaml.safe_load(Path("configs/study.yaml").read_text())["experiment_llm"]
    if LOCAL_TEST and not SETTINGS["models"]:
        return ec["models"], ec["models"]
    ok = []
    for m in ec["models"]:
        spec = SETTINGS["models"].get(m)
        if spec is None:
            problem = "no file list in the settings"
        elif spec["revision"] != ec["revisions"][m]:
            problem = "the settings name another revision than the registered one"
        else:
            problem = prepare_model(m, spec)
        note(f"model {m}: " + (f"NOT usable, {problem}" if problem else f"all {len(spec['files'])} files are the registered ones"))
        if not problem:
            ok.append(m)
    os.environ.update(HF_HOME=str(HF), HF_HUB_OFFLINE="1")
    return ec["models"], ok


# ------------------------------------------------------------------ 2. state of the previous session
def find_state():
    """The run folder of the previous session, or None in the first session. Checked before anything slow starts."""
    want = SETTINGS["expect_state"]
    found = sorted(INPUT.rglob("state.bin")) if INPUT.exists() else []   # a .tar.gz under a neutral name (Kaggle unpacks archives)
    if want is None and found:
        raise Stop("a saved run is attached, but this session was told to start a new one")
    if want is not None and (not found or sha(found[0]) != want):
        raise Stop(f"the saved run of the previous session is missing or not the expected one ({want[:16]}...)", again=True)
    return found[0] if found else None


def restore(found):
    want = SETTINGS["expect_state"]
    if found is None:
        return {"mode": SETTINGS["mode"], "commit": SETTINGS["commit"], "run_dir": None, "reference": None,
                "finished": False, "history": []}
    note(f"restoring the run folder of the previous session ({want[:16]}...)")
    with tarfile.open(found) as t:
        t.extractall(BASE, filter="data")
    st = json.loads((BASE / "state_meta.json").read_text())
    for k in ("mode", "commit"):
        if st[k] != SETTINGS[k]:
            raise Stop(f"the saved run has {k} {st[k]}, this session has {SETTINGS[k]}")
    (REPO / "runs").mkdir(exist_ok=True)
    shutil.move(str(BASE / "run"), str(REPO / st["run_dir"]))
    st["previous_state_sha256"] = want
    return st


# ------------------------------------------------------------------ 3. saved learners
def pair(folder, name):
    return folder / f"learners_{name}.csv", folder / f"items_{name}.csv"


def count(folder, name):
    p = pair(folder, name)[0]
    if not p.exists():
        return 0
    with open(p, "rb") as f:
        return max(0, sum(1 for _ in f) - 1)


def consistent(folder, name):
    """Every saved learner complete and present once, and the item file about exactly the same learners."""
    import pandas as pd
    lp, ip = pair(folder, name)
    if not lp.exists():
        return not ip.exists()
    try:
        L = pd.read_csv(lp)
        if L.duplicated(["condition", "learner"]).any() or L["post_acc"].isna().any() or L["delayed_acc"].isna().any():
            return False
        if name == "nets":
            return True
        I = pd.read_csv(ip, usecols=["condition", "learner", "test", "row"])
        if I.duplicated().any():
            return False
        n = I.groupby(["condition", "learner", "test"]).size().unstack(fill_value=0)
        same = all(n[t].nunique() == 1 and n[t].iloc[0] > 0 for t in ("pre", "post", "delayed")) and (n["transfer"] > 0).all()
        return bool(same) and set(n.index) == set(zip(L["condition"], L["learner"]))
    except Exception:  # noqa: BLE001  (a half-written file)
        return False


class Saver:
    """Follows one process: notices each save and keeps a copy of the last complete one. The process may already be writing
    the next save while its files are copied, so a copy counts only after it has been read back and is complete."""

    def __init__(self, folder, names, tag):
        self.folder, self.names, self.tag = folder, names, tag
        self.seen = dict.fromkeys(names, 0)
        for n in names:                      # what the previous session saved
            if self._t(n) and not self._keep(n):
                raise Stop(f"DAMAGED: {n}: the saved files of the previous session are not complete", again=True)
            self.seen[n] = self._t(n)

    def _t(self, name):
        p = pair(self.folder, name)[0]
        return p.stat().st_mtime_ns if p.exists() else 0

    def _keep(self, name):
        new, good = GOOD / "new", GOOD / self.tag
        shutil.rmtree(new, ignore_errors=True)
        new.mkdir(parents=True)
        good.mkdir(parents=True, exist_ok=True)
        for p in pair(self.folder, name):
            if p.exists():
                shutil.copy2(p, new / p.name)
        if not consistent(new, name):
            return False
        for p in new.iterdir():
            os.replace(p, good / p.name)
        return True

    def fresh(self):
        """Name of the run that was saved just now, or None."""
        for n in self.names:
            t = self._t(n)
            if t != self.seen[n] and self._keep(n):
                self.seen[n] = t
                return n
        return None

    def repair(self):
        """After the process has ended: keep the files if they are complete, else go back to the last good copy."""
        for n in self.names:
            if consistent(self.folder, n):
                continue
            for p in pair(self.folder, n):
                good = GOOD / self.tag / p.name
                if good.exists():
                    shutil.copy2(good, p)
                else:                        # cut off during the very first save
                    p.unlink(missing_ok=True)
            if not consistent(self.folder, n):
                raise Stop(f"DAMAGED: {n}: neither the saved files nor their copy are complete", again=True)
            note(f"{n}: the last save was cut off; went back to the save before it ({count(self.folder, n)} learners)")


def kill(proc):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


# ------------------------------------------------------------------ 4. the two processes
def start(cmd, gpu, logname):
    env = {**os.environ, **SETTINGS["env"]}
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    note(f"+ [GPU {gpu if gpu is not None else 'all'}] " + " ".join(map(str, cmd)))
    return subprocess.Popen(list(map(str, cmd)), stdout=open(OUT / logname, "ab"), stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)


HELPER = '''
# Computes the blinded-label learners with the registered function (ai2human.exp_llm.run_experiment_llm),
# the run's own settings (config_used.yaml) and the run's own cues (cues.json).
import json, sys, time
from pathlib import Path
import yaml
repo, run_dir, side = map(Path, sys.argv[1:4])
sys.path.insert(0, str(repo / "src"))
from ai2human import repro
from ai2human.cohort import build_cohort
from ai2human.exp_llm import run_experiment_llm
log = lambda m: print(time.strftime("%Y-%m-%dT%H:%M:%S"), "| helper |", m, flush=True)
cfg = yaml.safe_load((run_dir / "config_used.yaml").read_text())
repro.set_seed(cfg["study"]["master_seed"])
meta, feats, sigs, cohort = build_cohort(cfg, False, side, log)
del sigs
cues = json.loads((run_dir / "cues.json").read_text())
run_experiment_llm(cfg, meta, feats, cues, side, log, blinded=True)
log("helper finished")
'''


def fingerprint(rd):
    t = json.loads((rd / "teacher_metrics.json").read_text())
    return {"cues_sha256": sha(rd / "cues.json"), "teacher_sha256": t["weights_sha256"],
            "consensus_teachers_sha256": [e["weights_sha256"] for e in t.get("ensemble_for_cues", [])]}


def merge_helper(rd):
    if count(SIDE, "llm_blinded") <= count(rd, "llm_blinded"):
        return
    for name in ("learners_llm_blinded.csv", "items_llm_blinded.csv", "gate_llm_blinded.json"):
        shutil.copy2(SIDE / name, rd / name)
    shutil.copytree(SIDE / "example_prompts_blinded", rd / "example_prompts_blinded", dirs_exist_ok=True)
    note(f"blinded learners from the helper added to the run folder: {count(rd, 'llm_blinded')}")


def gpu_memory():
    try:
        r = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True,
                           capture_output=True, text=True, timeout=20)
        now = [int(x) for x in r.stdout.split()]
        old = STATUS.get("gpu_memory_max_mib") or [0] * len(now)
        STATUS["gpu_memory_max_mib"] = [max(a, b) for a, b in zip(now, old)]
    except Exception:  # noqa: BLE001
        pass


def alive(proc):
    return proc is not None and proc.poll() is None


def work(st, models_arg):
    """Runs until the study is finished, the time is up, or something is wrong."""
    import yaml
    cfg = yaml.safe_load(Path("configs/study.yaml").read_text())
    per = SETTINGS["pilot_n"] if PILOT else cfg["experiment_llm"]["n_per_condition"]
    total_main = len(cfg["conditions"]) * per
    limit = SETTINGS["budget_hours"] * 3600
    compare_mode = SETTINGS["compare_helper"]
    extra = SETTINGS["extra_args"]
    while True:
        rd = REPO / st["run_dir"] if st["run_dir"] else None
        main_done = rd is not None and count(rd, "llm") >= total_main
        parallel = SETTINGS["second_gpu"] and (compare_mode or not main_done)
        if rd is not None and not parallel and SIDE.exists():
            merge_helper(rd)
        cmd = [PY, "-W", "ignore", "run_study.py", "run", *extra]
        cmd += (["--pilot", str(per)] if PILOT else []) + models_arg
        cmd += ["--resume", st["run_dir"]] if st["run_dir"] else []
        before = set(os.listdir("runs")) if Path("runs").exists() else set()
        saver = Saver(rd, RUNS, "run") if rd is not None else None
        t_start = time.time()
        proc = start(cmd, 0 if SETTINGS["second_gpu"] and not LOCAL_TEST else None, "run_session.log")
        helper = helper_saver = helper_end = None
        checked = handed_over = time_up = False
        saves, t_mem = STATUS.setdefault("saves", []), 0
        try:
            while alive(proc) or alive(helper):
                time.sleep(1)
                if rd is None:
                    new = sorted(set(os.listdir("runs")) - before) if Path("runs").exists() else []
                    if not new:
                        continue
                    st["run_dir"], rd = f"runs/{new[0]}", REPO / "runs" / new[0]
                    saver = Saver(rd, RUNS, "run")
                saved = saver.fresh()
                helper_saved = helper_saver.fresh() if helper_saver else None
                for who, folder, name in (("gpu0", rd, saved), ("gpu1", SIDE, helper_saved)):
                    if name and len(saves) < 5000:
                        saves.append([round(time.time() - T0), who, name, count(folder, name)])
                if not LOCAL_TEST and time.time() - t_mem > 10:
                    t_mem = time.time()
                    gpu_memory()

                # teachers and cues must be exactly the ones of session 1 (the lesson files are written last)
                last = rd / "scrambled_lesson_blinded.txt"
                if not checked and alive(proc) and last.exists() and last.stat().st_mtime > t_start:
                    time.sleep(1)
                    fp = fingerprint(rd)
                    if st["reference"] is None:
                        st["reference"] = fp
                        note("teachers and cues recorded (first session)")
                    elif fp != st["reference"]:
                        kill(proc)
                        (OUT / "mismatch.json").write_text(json.dumps({"session_1": st["reference"], "now": fp}, indent=2))
                        raise Stop("MISMATCH: teachers or cues differ from session 1")
                    else:
                        note("teachers and cues identical to session 1")
                    checked = True
                    if parallel:
                        SIDE.mkdir(exist_ok=True)
                        for f in rd.glob("*_lesson_blinded.txt"):
                            shutil.copy2(f, SIDE / f.name)
                        (BASE / "helper.py").write_text(HELPER)
                        helper_saver = Saver(SIDE, ("llm_blinded",), "side")
                        helper = start([PY, "-W", "ignore", BASE / "helper.py", REPO, rd, SIDE],
                                       None if LOCAL_TEST else 1, "helper_session.log")

                # all main learners done and analysed: one process finishes the blinded learners
                a = rd / "analysis_llm.json"
                if parallel and not compare_mode and alive(proc) and count(rd, "llm") >= total_main \
                        and a.exists() and a.stat().st_mtime > t_start:
                    note("main learners complete; one process now finishes the blinded learners")
                    kill(proc)
                    handed_over = True

                time_up = time_up or time.time() - T0 > limit
                late = time.time() - T0 > limit + 2400
                if time_up and alive(proc) and (saved or late):
                    kill(proc)
                    STATUS["stopped_by_time"] = True
                if alive(helper) and (time_up or (not alive(proc) and not compare_mode)):
                    helper_end = helper_end or time.time() + 2400     # stop the helper at its next saved learner
                    if helper_saved or late or time.time() > helper_end or proc.returncode == 0:
                        kill(helper)
        finally:
            kill(proc)
            kill(helper)
            for x in (saver, helper_saver):
                if x is not None:
                    x.repair()
        if helper is not None:
            note(f"helper ended (exit {helper.returncode}) with {count(SIDE, 'llm_blinded')} learners")
            if helper.returncode > 0:
                STATUS["helper_failed"] = (OUT / "helper_session.log").read_text(errors="replace")[-1800:]
        if STATUS.get("stopped_by_time"):
            return "time is up; the next session goes on from here"
        if handed_over:
            continue
        if proc.returncode == 0:
            st["finished"] = True
            return "the run is finished"
        tail = (OUT / "run_session.log").read_text(errors="replace")[-1800:]
        raise Stop(f"the study stopped with exit code {proc.returncode}. Last lines:\n{tail}", again=True)


def compare(rd):
    """Pilot test: are the helper's learners the same as the ones of the registered command?"""
    import numpy as np
    import pandas as pd
    a, b = (pd.read_csv(pair(f, "llm_blinded")[1]) for f in (rd, SIDE))
    key = ["condition", "learner", "test", "row"]
    m = a.merge(b, on=key, suffixes=("_a", "_b"))
    d = np.abs(m.p_older_a - m.p_older_b)
    return {"items_registered_command": len(a), "items_helper": len(b), "items_matched": len(m),
            "identical_answers": int((d == 0).sum()), "largest_difference": float(d.max())}


def prompt_facts(rd, models):
    """Pilot only: prompt lengths with each model's own tokenizer, against its context window."""
    import yaml
    from transformers import AutoConfig, AutoTokenizer
    rev = yaml.safe_load(Path("configs/study.yaml").read_text())["experiment_llm"]["revisions"]
    out = {}
    for m in models:
        tok, cfg = AutoTokenizer.from_pretrained(m, revision=rev[m]), AutoConfig.from_pretrained(m, revision=rev[m])
        chat = lambda t: tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
        f = {"context_window": cfg.max_position_embeddings, "sliding_window": getattr(cfg, "sliding_window", None),
             "layer_types": sorted(set(getattr(cfg, "layer_types", None) or [])), "chat_wrapper": chat("PROMPT")}
        for p in sorted(rd.glob("example_prompts*/*.txt")):
            delayed = p.read_text()
            lesson, question = delayed.split("A DIFFERENT TASK:")[0], delayed[delayed.rindex("TEST CASE:"):]
            n = lambda t: len(tok.encode(chat(t), add_special_tokens=False))
            f[f"{p.parent.name}/{p.stem}"] = {"post_test_tokens": n(lesson + question), "delayed_test_tokens": n(delayed)}
        out[m] = f
    return out


# ------------------------------------------------------------------ 5. pack
def progress(st):
    rd = REPO / st["run_dir"]
    p = {n: count(rd, n) for n in RUNS}
    if SIDE.exists():
        p["llm_blinded_helper"] = count(SIDE, "llm_blinded")
    return p


def pack(st, result, ok):
    st["history"].append({"session": len(st["history"]) + 1, "started_utc": STATUS["started_utc"],
                          "ended_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "result": result.splitlines()[0],
                          "ok": ok, "progress": progress(st), "state_before_sha256": st.pop("previous_state_sha256", None)})
    (BASE / "state_meta.json").write_text(json.dumps(st, indent=2))
    with tarfile.open(OUT / "state.bin", "w:gz", compresslevel=5) as t:
        t.add(BASE / "state_meta.json", arcname="state_meta.json")
        t.add(REPO / st["run_dir"], arcname="run")
        if SIDE.exists():
            t.add(SIDE, arcname="side")
    shutil.copy2(BASE / "state_meta.json", OUT / "state_meta.json")
    digest = sha(OUT / "state.bin")
    (OUT / "state_sha256.txt").write_text(f"{digest}  state.bin\n")
    note(f"run folder packed: {digest[:16]}..., {(OUT / 'state.bin').stat().st_size / 1e6:.1f} MB, saved learners {progress(st)}")
    return digest


def last_line(st, packed):
    """One line for drive.py, which reads only the log: counts, times and fingerprints, never a score."""
    print("DRIVER " + json.dumps({
        **{k: STATUS.get(k) for k in ("ok", "again", "finished", "seconds", "progress", "gpu_memory_max_mib")},
        "result": STATUS["result"].splitlines()[0][:200], "state_sha256": packed,
        "reference": st.get("reference") if st else None}), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    BASE.mkdir(parents=True, exist_ok=True)
    st, ok, again, packed, result = None, False, False, None, ""
    try:
        check_gpus()
        found = find_state()
        get_code()
        models, usable = usable_models()
        missing = [m for m in models if m not in usable]
        if missing and not PILOT:
            raise Stop(f"no access to {missing}; nothing was run and no data were opened", again=True)
        models_arg = ["--llm-models", *usable] if missing else []
        if missing:
            note(f"pilot without {missing}")
        get_data()
        st = restore(found)
        if st["finished"]:
            raise Stop("the run was already finished; nothing to do", ok=True)
        result = work(st, models_arg)
        ok = True
        if SETTINGS["compare_helper"] and st["finished"]:
            STATUS["helper_check"] = compare(REPO / st["run_dir"])
            note(f"helper check: {STATUS['helper_check']}")
        if PILOT and not LOCAL_TEST:
            try:
                STATUS["prompt_facts"] = prompt_facts(REPO / st["run_dir"], usable)
            except Exception as e:  # noqa: BLE001
                STATUS["prompt_facts"] = f"failed: {type(e).__name__}: {e}"
    except Stop as e:
        result, ok, again = str(e), e.ok, e.again
    except Exception:  # noqa: BLE001
        result = "unexpected error in the session script:\n" + traceback.format_exc()[-2500:]
    note(result)
    keep_out = ("MISMATCH", "DAMAGED", "the run was already")        # then the last good run folder stays the valid one
    if st and st.get("run_dir") and (REPO / st["run_dir"]).exists() and not result.startswith(keep_out):
        try:
            packed = pack(st, result, ok)
        except Exception:  # noqa: BLE001
            ok = again = False
            note("packing failed:\n" + traceback.format_exc()[-1500:])
    STATUS.update(result=result, ok=ok, again=again, finished=bool(st and st.get("finished")), seconds=round(time.time() - T0))
    if st and st.get("run_dir") and (REPO / st["run_dir"]).exists():
        STATUS["progress"] = progress(st)
    note("session " + ("ok" if ok else "NOT ok"))
    last_line(st, packed)
    os.chdir("/")
    if not LOCAL_TEST:
        shutil.rmtree(BASE, ignore_errors=True)
    # no sys.exit: the session always ends normally, and session_status.json says what happened


if not os.environ.get("AI2HUMAN_NO_MAIN"):   # set only by the tests
    main()
