"""Query Crossref for journal/conference papers (covers MDPI, IEEE, Elsevier, Springer).

Usage:
  python crossref_search.py --tag a2_x1 --query "long-tailed ECG uncertainty multi-label" --rows 20
"""
import argparse
import html
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "search_results")


def fetch(url, retries=4, wait=8):
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "novelty-assessment/1.0 (mailto:2787840694@qq.com)"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"  retry {i + 1}/{retries}: {exc}", file=sys.stderr)
            time.sleep(wait * (i + 1))
    raise last


def clean_abstract(text):
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return " ".join(text.split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--query", required=True)
    ap.add_argument("--rows", type=int, default=20)
    ap.add_argument("--from-date", default="2024-01-01")
    ap.add_argument("--type", default="")
    ap.add_argument("--brief", action="store_true")
    ap.add_argument("--field", default="query.bibliographic")
    args = ap.parse_args()

    params = {
        "query.bibliographic": args.query,
        "rows": str(args.rows),
        "sort": "relevance",
        "select": "DOI,title,issued,container-title,author,abstract,type,URL",
    }
    filters = [f"from-pub-date:{args.from_date}"]
    if args.type:
        filters.append(f"type:{args.type}")
    params["filter"] = ",".join(filters)
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    data = fetch(url)
    items = data["message"]["items"]
    out = []
    for it in items:
        title = " ".join(it.get("title") or [""])
        venue = " ".join(it.get("container-title") or [""])
        issued = it.get("issued", {}).get("date-parts", [[None]])[0]
        date = "-".join(str(x) for x in issued if x is not None)
        authors = it.get("author") or []
        first = ""
        if authors:
            first = (authors[0].get("given", "") + " " + authors[0].get("family", "")).strip()
        out.append(
            {
                "doi": it.get("DOI", ""),
                "title": title,
                "date": date,
                "venue": venue,
                "type": it.get("type", ""),
                "first_author": first,
                "abstract": clean_abstract(it.get("abstract", "")),
                "url": it.get("URL", ""),
            }
        )
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, args.tag + ".json"), "w", encoding="utf-8") as f:
        json.dump({"query": args.query, "items": out}, f, ensure_ascii=False, indent=1)
    print(f"== {args.tag} | n={len(out)} | {args.query}")
    for o in out:
        print(f"[{o['date']}] {o['doi']} | {o['venue'][:55]} | {o['title'][:130]}")
        if not args.brief and o["abstract"]:
            print("    " + o["abstract"][:360])


if __name__ == "__main__":
    main()
