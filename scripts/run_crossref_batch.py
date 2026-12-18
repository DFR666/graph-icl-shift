"""Run a batch of Crossref queries defined in a JSON file (sequential, resumable)."""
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
        if os.path.exists(os.path.join(OUT_DIR, tag + ".json")) and not s.get("force"):
            print(f"skip existing {tag}")
            continue
        cmd = [
            sys.executable,
            os.path.join(HERE, "crossref_search.py"),
            "--tag", tag,
            "--query", s["query"],
            "--rows", str(s.get("rows", 20)),
            "--from-date", s.get("from_date", "2024-01-01"),
            "--brief",
        ]
        print(f"--- [{i + 1}/{len(specs)}] {tag}")
        subprocess.run(cmd)
        time.sleep(s.get("sleep", 1.5))


if __name__ == "__main__":
    main()
