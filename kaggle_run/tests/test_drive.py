"""Drives a whole pretend run against a pretend Kaggle: waiting, start, resume, rate limit, crash, problem, changed settings,
finish, download. Needs no account, no network and no data."""
import hashlib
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
    K = SimpleNamespace(status="COMPLETE", quota="GPU 1.00h 29.00h", push="Kernel version 1 successfully pushed.", pushed=[], log=[],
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
    monkeypatch.setattr(D, "ask", lambda what, name: K.log)

    def ended(sha, ok=True, finished=False, llm=5, again=False, result="time is up"):
        line = "DRIVER " + json.dumps({
            "ok": ok, "again": again, "finished": finished, "seconds": 3700, "gpu_memory_max_mib": [9000, 9000], "result": result,
            "progress": {"nets": 12, "llm": llm, "llm_blinded": 0, "llm_blinded_helper": 7},
            "state_sha256": sha, "reference": {"cues_sha256": "abc"} if sha else None}) + "\n"
        out = lambda data: {"stream_name": "stdout", "time": 3700.5, "data": data}
        K.log = [out("[  0s] checks\n"), out(line[:40]), {"stream_name": "stderr", "time": 3700.6, "data": "a warning\n"}, out(line[40:])]

    def cut_off():
        K.log = [{"stream_name": "stdout", "time": 5400.0, "data": "[  0s] checks\n"}]

    def last():
        return K.pushed[-1][0]["id"].split("/")[1], [x.split("/")[1] for x in K.pushed[-1][0]["kernel_sources"]]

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
    assert [x.split("/")[1] for x in meta["dataset_sources"]] == ["ai2human-llama", "ai2human-gemma"] and meta["model_sources"] == []
    assert "'expect_state': None" in src and "'mode': 'pilot'" in src
    # still running, then a rate limit: nothing is started twice, nothing is lost
    K.status = "RUNNING"
    assert step() == "ok" and len(K.pushed) == 1
    K.status, K.limited = "COMPLETE", True
    assert "fewer requests" in step() and state()["step"] == "running"
    K.limited = False
    # session 2 reads session 1's closing line and accepts only that run folder
    ended("a" * 64)
    assert step() == "ok" and state()["sessions"] == 2 and state()["expect_state"] == "a" * 64
    meta, src = K.pushed[-1]
    assert meta["id"].endswith("/ai2human-pilot-b") and meta["kernel_sources"][0].endswith("/ai2human-pilot") and "a" * 64 in src
    compile(src, "session.py", "exec")
    # session 2 crashes and Kaggle keeps nothing: the same notebook starts again from session 1's run folder, at most twice
    for n in (3, 4):
        cut_off()
        assert step() == "ok" and state()["sessions"] == n and state()["expect_state"] == "a" * 64
        assert last() == ("ai2human-pilot-b", ["ai2human-pilot"]) and state()["history"][-2]["hours"] == 1.5
    cut_off()
    assert step().startswith("look") and state()["step"] == "look" and step().startswith("look") and len(K.pushed) == 4
    state(step="push", failures_in_a_row=0)
    assert step() == "ok" and last() == ("ai2human-pilot-b", ["ai2human-pilot"])
    # a passing problem after some saved learners: the next session goes on from the newer run folder
    ended("b" * 64, ok=False, again=True, result="the study stopped with exit code 1")
    assert step() == "ok" and state()["expect_state"] == "b" * 64 and last() == ("ai2human-pilot", ["ai2human-pilot-b"])
    # a session whose files were damaged saves nothing: its learners do not count, and the last good run folder stays valid
    ended(None, ok=False, again=True, llm=9, result="DAMAGED: llm")
    assert step() == "ok" and state()["expect_state"] == "b" * 64 and last() == ("ai2human-pilot", ["ai2human-pilot-b"])
    assert state()["history"][-2]["learners"] is None
    # a problem that will not pass stops the run at once, until a person has looked
    ended(None, ok=False, result="MISMATCH: teachers or cues differ from session 1")
    assert step().startswith("look: MISMATCH") and state()["step"] == "look" and len(K.pushed) == 7
    state(step="push", failures_in_a_row=0)
    assert step() == "ok" and state()["sessions"] == 8 and last() == ("ai2human-pilot", ["ai2human-pilot-b"])
    # the learners' settings may not change during the run
    keep = state(session_settings_sha256="other")["session_settings_sha256"]
    assert "changed during the run" in step()
    state(session_settings_sha256=keep)
    # the end
    ended("c" * 64, finished=True, llm=12)
    assert step() == "ok" and state()["step"] == "finished"
    assert step() == "ok" and len(K.pushed) == 8 and state()["state_in"] == "ai2human-pilot"
    public = (log / "progress.json").read_text()
    assert json.loads(public)["learners_done"] == {"nets": 12, "llm": 12, "llm_blinded": 7}
    assert not any(w in public for w in ("acc", "auroc", "p_older", "accuracy"))


def test_a_model_without_a_private_dataset_comes_from_kaggle(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["drive.py", "pilot", "--log", str(tmp_path / "log")])
    spec = importlib.util.spec_from_file_location("drive4", DRIVE)
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    pushed = []

    def run(cmd, **kw):
        if cmd[1:3] == ["kernels", "push"]:
            pushed.append(json.loads((Path(cmd[4]) / "kernel-metadata.json").read_text()))
        return SimpleNamespace(returncode=0, stdout="Kernel version 1 successfully pushed.", stderr="")

    monkeypatch.setattr(D, "subprocess", SimpleNamespace(run=run))
    for datasets, from_kaggle in (([], ["llama-3.2", "gemma-2"]), (["me/ai2human-llama"], ["gemma-2"])):
        D.push({**D.START, "history": [], "session": {}, "datasets": datasets, "session_hours": 2, "weekly_hours": 30, "planned": {}})
        assert [m.split("/")[1] for m in pushed[-1]["model_sources"]] == from_kaggle and pushed[-1]["dataset_sources"] == datasets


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


def test_download_of_the_finished_run_is_checked(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["drive.py", "pilot", "--log", str(tmp_path / "log"), "--keep", str(tmp_path / "keep")])
    spec = importlib.util.spec_from_file_location("drive3", DRIVE)
    D = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(D)
    import requests
    monkeypatch.setattr(D, "ask", lambda what, name: {"state.bin": "address"})
    monkeypatch.setattr(requests, "get", lambda url, **k: SimpleNamespace(content=b"run folder", raise_for_status=lambda: None))
    good = {**D.START, "step": "finished", "sessions": 0, "state_in": "ai2human-pilot", "expect_state": hashlib.sha256(b"run folder").hexdigest()}
    (tmp_path / "log").mkdir()
    (tmp_path / "log" / "driver.json").write_text(json.dumps(good))
    D.main()
    assert (tmp_path / "keep" / "state.bin").read_bytes() == b"run folder"
    (tmp_path / "log" / "driver.json").write_text(json.dumps({**good, "expect_state": "0" * 64}))
    try:
        D.main()
        raise AssertionError("a wrong run folder was accepted")
    except D.Look:
        pass
