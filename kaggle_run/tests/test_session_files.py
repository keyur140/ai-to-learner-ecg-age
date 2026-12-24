"""The parts of session.py that protect the saved data and check the model files. No account, network, GPU or ECG data needed."""
import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

SESSION = Path(__file__).resolve().parents[1] / "session.py"
M = "google/gemma-2-2b-it"


@pytest.fixture
def S(tmp_path, monkeypatch):
    for d in ("out", "in/ai2human-gemma", "base", "run"):
        (tmp_path / d).mkdir(parents=True)
    for k, v in {"NO_MAIN": "1", "LOCAL_REPO": "x", "OUT": tmp_path / "out", "INPUT": tmp_path / "in", "BASE": tmp_path / "base"}.items():
        monkeypatch.setenv(f"AI2HUMAN_{k}", str(v))
    spec = importlib.util.spec_from_file_location("session", SESSION)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.tmp = tmp_path
    return mod


def write_run(folder, learners=6):
    groups = ["no_training", "feedback_only", "cue_training"]
    L = [{"condition": groups[i % 3], "learner": i // 3, "post_acc": 0.5, "delayed_acc": 0.5} for i in range(learners)]
    I = [{"condition": r["condition"], "learner": r["learner"], "test": t, "row": k, "p_older": 0.5}
         for r in L for t in ("pre", "post", "transfer", "delayed") for k in range(4)]
    pd.DataFrame(I).to_csv(folder / "items_llm.csv", index=False)
    pd.DataFrame(L).to_csv(folder / "learners_llm.csv", index=False)


def test_a_cut_off_save_goes_back_to_the_last_good_one(S):
    run = S.tmp / "run"
    write_run(run)
    items, learners = run / "items_llm.csv", run / "learners_llm.csv"
    good_i, good_l = items.read_bytes(), learners.read_bytes()
    saver = S.Saver(run, ("llm", "nets"), "u")
    assert S.consistent(run, "llm") and S.count(run, "llm") == 6
    lines = good_l.decode().splitlines(keepends=True)
    damaged = {"item file cut in half": (items, good_i[: len(good_i) // 2]),
               "item file one learner ahead": (learners, "".join(lines[:-1]).encode()),
               "learner file cut inside a line": (learners, good_l[:-9]),
               "a learner twice": (learners, "".join(lines + lines[-1:]).encode())}
    for what, (f, content) in damaged.items():
        f.write_bytes(content)
        assert not S.consistent(run, "llm"), what
        saver.repair()
        assert items.read_bytes() == good_i and learners.read_bytes() == good_l, what
    items.write_bytes(b"x")
    (S.GOOD / "u" / "items_llm.csv").write_bytes(b"x")
    with pytest.raises(S.Stop, match="DAMAGED"):
        saver.repair()
    with pytest.raises(S.Stop, match="DAMAGED: llm"):               # a damaged run folder is refused at the start
        S.Saver(run, ("nets", "llm", "llm_blinded"), "v")


def test_a_save_that_is_still_being_written_is_not_kept(S):
    run, kept = S.tmp / "run", S.GOOD / "u"
    write_run(run)
    items, learners = run / "items_llm.csv", run / "learners_llm.csv"
    saver = S.Saver(run, ("llm",), "u")
    assert saver.fresh() is None and S.count(kept, "llm") == 6
    write_run(run, learners=9)                                      # save with 9 learners; then the next save begins at once
    whole = items.read_bytes()
    items.write_bytes(whole[: len(whole) // 2])
    assert saver.fresh() is None and S.count(kept, "llm") == 6 and S.consistent(kept, "llm")
    before = {f: (f.read_bytes(), f.stat().st_mtime_ns) for f in (items, learners)}
    saver.repair()                                                  # stopped right now: back to the 6 learners
    assert S.count(run, "llm") == 6 and S.consistent(run, "llm")
    for f, (content, t) in before.items():                          # not stopped: the item file is finished a moment later
        f.write_bytes(whole if f == items else content)
        os.utime(f, ns=(t, t))
    assert saver.fresh() == "llm" and S.count(kept, "llm") == 9 and saver.fresh() is None


def test_a_cut_off_first_save_starts_from_zero(S):
    run = S.tmp / "run"
    saver = S.Saver(run, ("llm",), "u")
    write_run(run)
    (run / "learners_llm.csv").unlink()                             # the item file is written first
    saver.repair()
    assert not list(run.iterdir()) and S.count(run, "llm") == 0 and S.consistent(run, "llm")


def test_only_the_expected_run_folder_is_accepted(S):
    f = S.tmp / "in" / "state.bin"
    assert S.find_state() is None                                   # first session, nothing attached
    f.write_bytes(b"run folder")
    with pytest.raises(S.Stop, match="told to start a new one"):
        S.find_state()
    S.SETTINGS["expect_state"] = hashlib.sha256(b"run folder").hexdigest()
    assert S.find_state() == f
    f.write_bytes(b"another run folder")
    with pytest.raises(S.Stop, match="not the expected one"):
        S.find_state()


def test_model_files_are_checked_byte_by_byte(S):
    small, large = b'{"a": 1}\n', b"weights" * 1000
    d = S.tmp / "in" / "ai2human-gemma"
    (d / "gemma__config.json").write_bytes(small)
    (d / "gemma__model.safetensors").write_bytes(large)
    spec = {"revision": "abc", "prefix": "gemma__", "kaggle_model": "google/gemma-2/transformers/gemma-2-2b-it/2",
            "files": {"config.json": hashlib.sha1(b"blob %d\0" % len(small) + small).hexdigest(),     # as git and Hugging Face do
                      "model.safetensors": hashlib.sha256(large).hexdigest()}}
    assert S.prepare_model(M, spec) is None
    folder = S.HF / "hub" / "models--google--gemma-2-2b-it" / "snapshots" / "abc"
    assert sorted(p.name for p in folder.iterdir()) == ["config.json", "model.safetensors"]
    (d / "gemma__model.safetensors").write_bytes(large[:-1] + b"X")
    assert "model.safetensors" in S.prepare_model(M, spec)
    (d / "gemma__model.safetensors").unlink()
    assert "not attached" in S.prepare_model(M, spec)
    # the missing file from Kaggle's own copy; another model's file with the same name is never used
    other, own = (S.tmp / "in" / "models" / x for x in ("metaresearch/llama-3.2/transformers/3b-instruct/1", spec["kaggle_model"]))
    for folder_, content in ((other, large), (own, large[:-1] + b"X")):
        folder_.mkdir(parents=True)
        (folder_ / "model.safetensors").write_bytes(content)
    assert "model.safetensors differs" in S.prepare_model(M, spec)
    (own / "model.safetensors").write_bytes(large)
    assert S.prepare_model(M, spec) is None and (folder / "model.safetensors").resolve() == own / "model.safetensors"
