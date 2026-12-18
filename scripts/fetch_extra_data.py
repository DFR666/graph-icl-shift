"""Download extra public graphs (Citeseer, PubMed, Coauthor-CS) through a CDN mirror.

The direct GitHub endpoints are unreachable from this network, so the raw files
are fetched from jsDelivr with HTTP range resume and length verification.
Files are placed in the layout expected by torch_geometric so that the
standard dataset classes can process them offline.
"""
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

PLANETOID = "https://cdn.jsdelivr.net/gh/kimiyoung/planetoid@master/data/ind.{name}.{suffix}"
BENCH = "https://cdn.jsdelivr.net/gh/shchur/gnn-benchmark@master/data/npz/{file}"

JOBS = []
for name, folder in [("citeseer", "Citeseer"), ("pubmed", "PubMed")]:
    for suf in ["x", "tx", "allx", "y", "ty", "ally", "graph", "test.index"]:
        JOBS.append((PLANETOID.format(name=name, suffix=suf),
                     os.path.join(DATA, folder, "raw", f"ind.{name}.{suf}")))
JOBS.append((BENCH.format(file="ms_academic_cs.npz"),
             os.path.join(DATA, "CS", "raw", "ms_academic_cs.npz")))


def remote_size(url, timeout=40, retries=5):
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return int(r.headers.get("Content-Length", 0))
        except Exception:
            time.sleep(2)
    return 0


def fetch(url, dest, retries=12):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    total = remote_size(url)
    for attempt in range(1, retries + 1):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if total and have >= total:
            return True
        req = urllib.request.Request(url)
        if have > 0:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=90) as r, open(dest, "ab") as f:
                while True:
                    chunk = r.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
            if total == 0:
                return True
        except Exception as e:  # network stalls are expected on this proxy
            print(f"  retry {attempt} {os.path.basename(dest)}: {type(e).__name__}", flush=True)
            time.sleep(2)
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if total and have >= total:
            return True
    return False


def main():
    ok = True
    for url, dest in JOBS:
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            try:
                if remote_size(url) == os.path.getsize(dest):
                    print("skip", dest, flush=True)
                    continue
            except Exception:
                pass
        t = time.time()
        print("get", dest, flush=True)
        done = fetch(url, dest)
        print("  ->", "ok" if done else "FAILED", round(time.time() - t, 1), "s",
              os.path.getsize(dest) if os.path.exists(dest) else 0, flush=True)
        ok = ok and done
    print("ALL DONE" if ok else "SOME FAILED", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
