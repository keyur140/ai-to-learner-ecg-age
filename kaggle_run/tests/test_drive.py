"""Drives a whole pretend run against a pretend Kaggle: waiting, start, resume, rate limit, problem, changed settings, finish.
Needs no account, no network and no data."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

DRIVE = Path(__file__).resolve().parents[1] / "drive.py"


def test_whole_pretend_run(tmp_path, monkeypatch):
    log = tmp_path / "log"
    monkeypatch.setattr(sys, "argv", ["drive.py", "pilot", "--log", str(log)])
    spec = importlib.util.spec_from_file_location("drive", DRIVE)
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    K = SimpleNamespace(status="COMPLETE", quota="GPU 1.00h 29.00h", push="Kernel version 1 successfully pushed.", pushed=[], files={},
                        limited=False)

    def run(cmd, **kw):
        assert cmd[0] == "kaggle"
        ok = lambda text: SimpleNamespace(returncode=0, stdout=text, stderr="")
        if cmd[1] == "quota":
            return ok(K.quota)
        if K.limited:
            return SimpleNamespace(returncode=1, stdout="429 Client Error: Too Many Requests", stderr="")
        if cmd[2] == "status":
            return ok(f'has status "KernelWorkerStatus.{K.status}"')
        assert cmd[2] == "push"
        if "successfully" in K.push:
            K.pushed.append((json.loads((Path(cmd[4]) / "kernel-metadata.json").read_text()), (Path(cmd[4]) / "session.py").read_text()))
        return ok(K.push)

    monkeypatch.setattr(D, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(D, "session_files", lambda n: ({k: k for k in K.files}, "log text"))
    monkeypatch.setattr(D, "fetch", lambda url, dest: Path(dest).write_text(K.files[url]))

    def ended(sha, ok=True, finished=False, llm=5):
        K.files = {"session_status.json": json.dumps({"seconds": 3700, "result": "time is up", "ok": ok, "finished": finished,
                                                      "progress": {"nets": 12, "llm": llm, "llm_blinded": 0, "llm_blinded_helper": 7}}),
                   "state.bin": "x", "state_sha256.txt": sha + "  state.bin",
                   "state_meta.json": json.dumps({"reference": {"cues_sha256": "abc"}})}

    def step():
        try:
            D.main()
            return "ok"
        except D.Wait as e:
            return f"wait: {e}"
        except D.Look as e:
            return f"look: {e}"

    def state(**change):
        d = json.loads((log / "driver.json").read_text())
        if change:
            (log / "driver.json").write_text(json.dumps({**d, **change}))
        return d

    # nothing starts without free hours or a free GPU
    K.quota = "GPU 29.90h 0.10h"
    assert "GPU hours left" in step() and not log.exists()
    K.quota, K.push = "GPU 1.00h 29.00h", "Kernel push error: Maximum batch GPU session count of 2 reached."
    assert "not started" in step() and not K.pushed
    # session 1: private, no earlier run folder
    K.push = "Kernel version 1 successfully pushed."
    assert step() == "ok" and state()["step"] == "running" and state()["sessions"] == 1
    meta, src = K.pushed[-1]
    assert meta["id"].endswith("/ai2human-pilot") and meta["kernel_sources"] == [] and meta["is_private"] is True
    assert "'expect_state': None" in src and "'mode': 'pilot'" in src
    # still running, then a rate limit: nothing is started twice, nothing is lost
    K.status = "RUNNING"
    assert step() == "ok" and len(K.pushed) == 1
    K.status, K.limited = "COMPLETE", True
    assert "fewer requests" in step() and state()["step"] == "running"
    K.limited = False
    # session 2 reads session 1's files and accepts only that run folder
    ended("a" * 64)
    assert step() == "ok" and state()["sessions"] == 2 and state()["expect_state"] == "a" * 64
    meta, src = K.pushed[-1]
    assert meta["id"].endswith("/ai2human-pilot-b") and meta["kernel_sources"][0].endswith("/ai2human-pilot") and "a" * 64 in src
    compile(src, "session.py", "exec")
    # a problem stops the run until a person has looked
    ended("b" * 64, ok=False)
    assert step().startswith("look") and state()["step"] == "look" and step().startswith("look") and len(K.pushed) == 2
    state(step="push")
    assert step() == "ok" and state()["sessions"] == 3 and K.pushed[-1][0]["id"].endswith("/ai2human-pilot")
    # the learners' settings may not change during the run
    keep = state(session_settings_sha256="other")["session_settings_sha256"]
    assert "changed during the run" in step()
    state(session_settings_sha256=keep)
    # the end
    ended("c" * 64, finished=True, llm=12)
    assert step() == "ok" and state()["step"] == "finished"
    assert step() == "ok" and len(K.pushed) == 3
    public = (log / "progress.json").read_text()
    assert json.loads(public)["learners_done"] == {"nets": 12, "llm": 12, "llm_blinded": 7}
    assert not any(w in public for w in ("acc", "auroc", "p_older", "accuracy"))


def test_real_run_waits_for_the_author(tmp_path, monkeypatch, capsys):
    if (DRIVE.parent / "AUTHOR_GO.md").exists():
        return                                                     # the author has given the go
    monkeypatch.setattr(sys, "argv", ["drive.py", "confirmatory", "--log", str(tmp_path)])
    spec = importlib.util.spec_from_file_location("drive2", DRIVE)
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    monkeypatch.setattr(D, "subprocess", None)                     # any call to Kaggle would fail
    D.main()
    assert "waiting for the author's go" in capsys.readouterr().out and not list(tmp_path.iterdir())
