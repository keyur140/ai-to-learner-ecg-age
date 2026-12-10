"""Fail if REPRODUCE.md disagrees with prereg/LOCK.json or configs/study.yaml.

Reads only frozen metadata files. Never touches data, runs or the sealed test fold.
"""
import json
import pathlib
import sys

import yaml

root = pathlib.Path(__file__).resolve().parent.parent
doc = (root / "REPRODUCE.md").read_text(encoding="utf-8")
lock = json.loads((root / "prereg/LOCK.json").read_text(encoding="utf-8"))
cfg = yaml.safe_load((root / "configs/study.yaml").read_text(encoding="utf-8"))

need = {f"lock {k}": lock[k] for k in ("prereg_digest", "config_sha256", "code_digest", "run_script_sha256")}
need["lock version"] = lock["version"]
need["lock time"] = lock["locked_utc"]
seed = cfg["study"]["master_seed"]
need["master seed"] = str(seed)
need["placebo seed"] = str(seed + 7)
for model, rev in cfg["experiment_llm"]["revisions"].items():
    need[f"model {model}"] = model
    need[f"revision {model}"] = rev

bad = 0
for what, value in need.items():
    ok = str(value) in doc
    bad += not ok
    print(("OK  " if ok else "FAIL"), what, value)
for name in ("NOTICE.md", "CITATION.cff", "LICENSE", "PACKAGE_SHA256SUMS.txt"):
    ok = (root / name).is_file() and (root / name).stat().st_size > 0
    bad += not ok
    print(("OK  " if ok else "FAIL"), "file present", name)
print(f"{len(need) + 4 - bad}/{len(need) + 4} checks passed")
sys.exit(1 if bad else 0)
