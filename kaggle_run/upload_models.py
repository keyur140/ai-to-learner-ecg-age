"""Brings the two licence-gated learner models to Kaggle, one after the other, as PRIVATE datasets of the author.

    python upload_models.py check     only shows whether Hugging Face gives access
    python upload_models.py upload    downloads the registered files, checks every fingerprint, uploads, deletes the local copy

Access comes from the author's own Hugging Face account (licences accepted there). This script never sees the token:
the cloud environment adds it to requests to huggingface.co. The datasets stay private, nothing is passed on to others.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
USER = "keyurpatel26"
NAMES = {"llama__": "ai2human-llama", "gemma__": "ai2human-gemma"}


def digest(p, like):
    import hashlib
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
    r = subprocess.run(["curl", "-s", "-L", "-m", "60", "-o", "/dev/null", "-w", "%{http_code}", url(m, spec, "config.json")],
                       capture_output=True, text=True)
    return r.stdout.strip()


models = {m: s for m, s in json.loads((HERE / "models.json").read_text()).items() if s["prefix"]}
codes = {m: access(m, s) for m, s in models.items()}
for m, c in codes.items():
    print(f"{m}: {'access ok' if c == '200' else 'NO access (HTTP ' + c + ')'}")
if sys.argv[1] != "upload":
    sys.exit(0 if all(c == "200" for c in codes.values()) else 3)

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
            subprocess.run(["curl", "-s", "-S", "-L", "-C", "-", "--retry", "5", "--retry-delay", "5", "-o", str(p), url(m, spec, f)])
            if p.exists() and digest(p, want) != want and p.stat().st_size < 1 << 20:
                p.unlink()                      # an error page, not the file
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
