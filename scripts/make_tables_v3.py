"""Build paper/TABLES_V3.md from TABLES_V2.md: renumber captions to the v3
section order and splice in the E11 tables (and E12/E13 tables when present).

Run:  <python> scripts/make_tables_v3.py
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
PARTS = os.path.join(PAPER, "v3_parts")

TBL_MAP = {"1": "5", "2": "6", "3": "1", "3b": "2", "4": "7", "5": "8",
           "5b": "9", "6": "10", "7": "11", "8": "12", "9": "13"}


def main():
    lines = open(os.path.join(PAPER, "TABLES_V2.md"), encoding="utf-8").read().splitlines()
    out = []
    for ln in lines:
        m = re.match(r"^(## Table )(\d+)([a-z]?)(.*)$", ln)
        if m:
            key = m.group(2) + m.group(3)
            ln = m.group(1) + TBL_MAP.get(key, key) + m.group(4)
        else:
            m2 = re.match(r"^(\*\*Table )(\d+)([a-z]?)(\. .*)$", ln)
            if m2:
                key = m2.group(2) + m2.group(3)
                ln = m2.group(1) + TBL_MAP.get(key, key) + m2.group(4)
        out.append(ln)

    text = "\n".join(out) + "\n"

    e11 = open(os.path.join(PARTS, "tables_e11.md"), encoding="utf-8").read().strip()
    anchor = "\n## Table 7. Clean reference on the five core graphs"
    assert anchor in text
    text = text.replace(anchor, "\n" + e11 + "\n" + anchor, 1)

    extra = os.path.join(PARTS, "tables_e12e13.md")
    if os.path.exists(extra):
        blk = open(extra, encoding="utf-8").read().strip()
        anchor2 = "\n## Table A1. Paired statistics on seven graphs"
        assert anchor2 in text
        text = text.replace(anchor2, "\n" + blk + "\n" + anchor2, 1)

    # sort table blocks by number, appendix tables last
    head, *rest = re.split(r"(?m)^(?=## Table )", text)
    def key(blk):
        m = re.match(r"## Table (A?)(\d+)", blk)
        return (1, int(m.group(2))) if m.group(1) else (0, int(m.group(2)))
    blocks = sorted([b for b in rest if b.strip()], key=key)
    text = head + "".join(blocks)

    dst = os.path.join(PAPER, "TABLES_V3.md")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(text)
    caps = [ln for ln in text.splitlines() if ln.startswith("## Table ") or ln.startswith("**Table ")]
    print("wrote", dst, "| captions", len(caps))
    for c in caps:
        print("  ", c[:80])


if __name__ == "__main__":
    main()
