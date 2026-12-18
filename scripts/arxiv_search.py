"""Query the arXiv API and store compact results for novelty assessment.

Usage:
  python arxiv_search.py --tag a2_q1 --query 'abs:"long-tailed" AND abs:"ECG"' --max 25
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "search_results")


def fetch(query, max_results, sort="submittedDate", retries=5, wait=12):
    params = {
        "search_query": query,
        "start": 0,
        "max_results": str(max_results),
        "sortBy": sort,
        "sortOrder": "descending",
    }
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "novelty-assessment/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"  retry {attempt + 1}/{retries} after error: {exc}", file=sys.stderr)
            time.sleep(wait * (attempt + 1))
    raise last_err


def parse(xml_bytes):
    root = ET.fromstring(xml_bytes)
    total = root.find("{http://a9.com/-/spec/opensearch/1.1/}totalResults")
    entries = []
    for e in root.findall("a:entry", NS):
        eid = e.find("a:id", NS).text.strip()
        arxiv_id = eid.rsplit("/abs/", 1)[-1]
        title = " ".join(e.find("a:title", NS).text.split())
        summary = " ".join(e.find("a:summary", NS).text.split())
        published = e.find("a:published", NS).text[:10]
        updated = e.find("a:updated", NS).text[:10]
        authors = [a.find("a:name", NS).text for a in e.findall("a:author", NS)]
        comment = e.find("arxiv:comment", NS)
        comment = " ".join(comment.text.split()) if comment is not None and comment.text else ""
        categories = [c.get("term") for c in e.findall("a:category", NS)]
        entries.append(
            {
                "id": arxiv_id,
                "title": title,
                "published": published,
                "updated": updated,
                "authors": authors,
                "comment": comment,
                "categories": categories,
                "summary": summary,
            }
        )
    return (total.text if total is not None else "0"), entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--max", type=int, default=25)
    ap.add_argument("--sort", default="submittedDate")
    ap.add_argument("--min-date", default="", help="drop entries published before this YYYY-MM-DD")
    ap.add_argument("--brief", action="store_true")
    args = ap.parse_args()

    raw = fetch(args.query, args.max, args.sort)
    total, entries = parse(raw)
    if args.min_date:
        entries = [e for e in entries if e["published"] >= args.min_date]

    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, args.tag + ".json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"query": args.query, "total": total, "entries": entries}, f, ensure_ascii=False, indent=1)

    print(f"== {args.tag} | total={total} kept={len(entries)} | {args.query}")
    for e in entries:
        print(f"[{e['published']}] {e['id']} | {e['title'][:150]}")
        if not args.brief:
            print("    " + e["summary"][:420])
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
