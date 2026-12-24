"""Brings the two licence-gated learner models to Kaggle, one after the other, as PRIVATE datasets of the author.

    python upload_models.py check     only shows whether Hugging Face gives access
    python upload_models.py upload    downloads the registered files, checks every fingerprint, uploads, deletes the local copy

Access comes from the author's own Hugging Face account (licences accepted there). In the author's cloud environment this
script never sees the token, because the environment adds it to requests to huggingface.co; elsewhere, set HF_TOKEN.
The datasets stay private, nothing is passed on to others.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
USER = "keyurpatel26"
NAMES = {"llama__": "ai2human-llama", "gemma__": "ai2human-gemma"}


def curl(*args):
    """Calls curl. HF_TOKEN, if set, goes in through stdin, so it never shows in a process list; curl sends it only to
    huggingface.co, not to the storage server that huggingface.co points to."""
    conf = f'header = "Authorization: Bearer {os.environ["HF_TOKEN"]}"\n' if os.environ.get("HF_TOKEN") else ""
    return subprocess.run(["curl", "-K", "-", "-s", "-S", "-L", *map(str, args)], input=conf, capture_output=True, text=True)


def digest(p, like):
    """Fingerprint as Hugging Face publishes it: SHA-256 for large files, git blob SHA-1 for small ones."""
    if len(like) == 64:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        return h.hexdigest()
    b = Path(p).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def url(m, spec, f):
    return f"https://huggingface.co/{m}/resolve/{spec['revision']}/{f}"


def access(m, spec):
    return curl("--retry", 3, "-m", 60, "-o", "/dev/null", "-w", "%{http_code}", url(m, spec, "config.json")).stdout.strip()


models = {m: s for m, s in json.loads((HERE / "models.json").read_text()).items() if s["prefix"]}
codes = {m: access(m, s) for m, s in models.items()}
for m, c in codes.items():
    print(f"{m}: {'access ok' if c == '200' else 'NO access (HTTP ' + c + ')'}")
everything = all(c == "200" for c in codes.values())
if sys.argv[1] != "upload":
    sys.exit(0 if everything else 3)

for m, spec in models.items():
    if codes[m] != "200":
        continue
    name = NAMES[spec["prefix"]]
    if "ready" in subprocess.run(["kaggle", "datasets", "status", f"{USER}/{name}"], capture_output=True, text=True).stdout.lower():
        print(f"{name}: already on Kaggle")
        continue
    d = HERE / "models_tmp" / name
    d.mkdir(parents=True, exist_ok=True)
    for f, want in spec["files"].items():
        p = d / (spec["prefix"] + f)
        for _ in range(4):
            if p.exists() and digest(p, want) == want:
                break
            r = curl("-f", "-C", "-", "--retry", 5, "--retry-delay", 5, "-o", p, url(m, spec, f))      # goes on after a cut
            if r.returncode:
                print(f"  {f}: {r.stderr.strip()[-200:]}", flush=True)
        if not p.exists() or digest(p, want) != want:
            sys.exit(f"{m}/{f}: could not be downloaded or is not the registered file")
        print(f"  {f}: is the registered file", flush=True)
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": name, "id": f"{USER}/{name}", "licenses": [{"name": "other"}]}))
    r = subprocess.run(["kaggle", "datasets", "create", "-p", str(d)], capture_output=True, text=True)   # private by default
    out = (r.stdout + r.stderr).strip()
    print(f"{name}: {out[-300:]}")
    if r.returncode or "error" in out.lower():
        sys.exit("upload failed; run again, the checked files are kept")
    shutil.rmtree(d)
sys.exit(0 if everything else 3)
