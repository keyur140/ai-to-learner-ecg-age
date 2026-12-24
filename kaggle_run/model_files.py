"""Writes models.json: the files of the three registered learner models with their public fingerprints.

    python model_files.py <configs/study.yaml of the registered version>

The list comes from Hugging Face's public listing of the registered revisions (no login needed): SHA-256 for large
files, git blob SHA-1 for small ones. The notebook refuses a model if one byte is different.
"""
import json
import sys
import urllib.request
from pathlib import Path

import yaml

# the two licence-gated models: name prefix in the author's private datasets, and Kaggle's own copy
PREFIX = {"Qwen/Qwen2.5-3B-Instruct": None, "meta-llama/Llama-3.2-3B-Instruct": "llama__", "google/gemma-2-2b-it": "gemma__"}
KAGGLE = {"Qwen/Qwen2.5-3B-Instruct": None, "meta-llama/Llama-3.2-3B-Instruct": "metaresearch/llama-3.2/transformers/3b-instruct/1",
          "google/gemma-2-2b-it": "google/gemma-2/transformers/gemma-2-2b-it/2"}
ec = yaml.safe_load(Path(sys.argv[1]).read_text())["experiment_llm"]
out = {}
for m in ec["models"]:
    rev = ec["revisions"][m]
    d = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{m}/revision/{rev}?blobs=true", timeout=60))
    assert d["sha"] == rev
    files = {s["rfilename"]: (s.get("lfs") or {}).get("sha256") or s["blobId"] for s in d["siblings"]}
    size = {s["rfilename"]: s["size"] for s in d["siblings"]}
    keep = [f for f in sorted(files) if "/" not in f and f.endswith((".json", ".safetensors", ".model", "merges.txt"))]
    out[m] = {"revision": rev, "prefix": PREFIX[m], "kaggle_model": KAGGLE[m], "files": {f: files[f] for f in keep}}
    print(m, rev[:12], f"{sum(size[f] for f in keep) / 1e9:.2f} GB:", ", ".join(keep))
Path(__file__).with_name("models.json").write_text(json.dumps(out, indent=1))
