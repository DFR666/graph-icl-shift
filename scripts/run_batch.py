"""Run a batch of arXiv queries defined in a JSON file (sequential, resumable)."""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "search_results")


def main():
    spec_path = sys.argv[1]
    with open(spec_path, "r", encoding="utf-8") as f:
        specs = json.load(f)
    for i, s in enumerate(specs):
        tag = s["tag"]
        out_path = os.path.join(OUT_DIR, tag + ".json")
        if os.path.exists(out_path) and not s.get("force"):
            print(f"skip existing {tag}")
            continue
        cmd = [
            sys.executable,
            os.path.join(HERE, "arxiv_search.py"),
            "--tag", tag,
            "--query", s["query"],
            "--max", str(s.get("max", 25)),
        ]
        if s.get("min_date"):
            cmd += ["--min-date", s["min_date"]]
        if s.get("brief", True):
            cmd += ["--brief"]
        print(f"--- [{i + 1}/{len(specs)}] {tag}")
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"FAILED {tag}")
        time.sleep(s.get("sleep", 8))


if __name__ == "__main__":
    main()
