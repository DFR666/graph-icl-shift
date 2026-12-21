"""Checks for the v5 submission manuscript (paper/DRAFT_V5.md and the built docx).

Usage: python scripts/check_manuscript_v5.py
Exits non-zero if any hard check fails.
"""
import html
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
MD = os.path.join(PAPER, "DRAFT_V5.md")
DOCX = os.path.join(PAPER, "D1_GraphICL_manuscript_v5.docx")

problems = []


def check(cond, msg):
    if not cond:
        problems.append(msg)
    print(("OK   " if cond else "FAIL ") + msg)


def clean(s):
    s = s.replace("**", "").replace("`", "")
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def main():
    md = open(MD, encoding="utf-8").read()

    # ---- abstract ----
    abst = md[md.index("## Abstract") + len("## Abstract"):md.index("**Keywords:**")].strip()
    plain = abst.replace("**", "")
    aw = len([w for w in plain.split() if re.search(r"[A-Za-z0-9]", w)])
    nums = re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?", plain)
    labels = re.findall(r"^\*\*(\w+)\.\*\*", abst, flags=re.M)
    check(aw <= 250, "abstract words = %d (<= 250)" % aw)
    check(len(nums) <= 15, "abstract numeric tokens = %d (<= 15): %s" % (len(nums), nums))
    check(labels == ["Background", "Methods", "Results", "Conclusions"],
          "structured abstract labels = %s" % labels)

    # ---- main text word count (prose only) ----
    main = md[md.index("## 1. Introduction"):md.index("## Declarations")]
    prose = "\n".join(l for l in main.splitlines()
                      if not l.strip().startswith("|") and not l.strip().startswith("!")
                      and not l.strip().startswith("**Table") and not l.strip().startswith("**Fig."))
    prose = re.sub(r"`[^`]*`", "", prose)
    prose = re.sub(r"[#*|_>]", " ", prose)
    pw = len([w for w in prose.split() if re.search(r"[A-Za-z0-9]", w)])
    check(pw <= 10000, "main-text prose words = %d (<= 10000)" % pw)

    # ---- table and figure numbering ----
    main_tabs = [int(x) for x in re.findall(r"^\*\*Table (\d+)\.\*\*", md, flags=re.M)]
    main_figs = [int(x) for x in re.findall(r"^\*\*Fig\. (\d+)\.\*\*", md, flags=re.M)]
    app_tabs = re.findall(r"^## Table (B\d+)\.", md, flags=re.M)
    app_figs = re.findall(r"^\*\*Figure (B\d+)\.\*\*", md, flags=re.M)
    check(main_tabs == list(range(1, 9)), "main tables numbered 1..8: %s" % main_tabs)
    check(main_figs == list(range(1, 6)), "main figures numbered 1..5: %s" % main_figs)
    check(app_tabs == ["B%d" % i for i in range(1, 22)], "appendix tables numbered B1..B21: %d" % len(app_tabs))
    check(app_figs == ["B%d" % i for i in range(1, 7)], "appendix figures numbered B1..B6: %s" % app_figs)

    # ---- cross references resolve ----
    defined_tabs = set(str(x) for x in main_tabs)
    defined_figs = set(str(x) for x in main_figs)
    defined_btabs = set(app_tabs)
    text = re.sub(r"^\*\*Table \d+\.\*\*.*$", "", md, flags=re.M)
    text = re.sub(r"^## Table B\d+\..*$", "", text, flags=re.M)
    bad_t = sorted(set(re.findall(r"(?<!Appendix )Table (\d+)(?!\.)", text)) - defined_tabs)
    bad_f = sorted(set(re.findall(r"Fig\. (\d+)", text)) - defined_figs)
    bad_b = sorted(set(re.findall(r"Table (B\d+)", text)) - defined_btabs)
    check(not bad_t, "in-text Table N references resolve: bad=%s" % bad_t)
    check(not bad_f, "in-text Fig. N references resolve: bad=%s" % bad_f)
    check(not bad_b, "appendix Table Bxx references resolve: bad=%s" % bad_b)

    # ---- hygiene ----
    check(not re.search(r"\bE\d+[a-z]?\b", md), "no experiment codes (E1..En) in manuscript")
    bad_path = [l for l in md.splitlines() if "outputs/" in l and not l.strip().startswith("!")]
    check(not bad_path, "no outputs/ paths outside image links: %d" % len(bad_path))

    # ---- citations ----
    refs = md[md.index("## References"):md.index("## Appendix A")]
    nrefs = len(re.findall(r"^\[\d+\]", refs, flags=re.M))
    cited = set()
    big = []
    for grp in re.findall(r"\[([\d,\s]+)\]", md[:md.index("## References")]):
        vals = [int(x.strip()) for x in grp.split(",") if x.strip().isdigit()]
        if 0 in vals:
            continue  # interval such as [0, 1]
        for v in vals:
            cited.add(v)
            if v > nrefs:
                big.append(v)
    check(nrefs == 64, "reference list entries = %d" % nrefs)
    check(not big, "no citation index above %d: %s" % (nrefs, big))
    uncited = sorted(set(range(1, nrefs + 1)) - cited)
    check(not uncited, "all references cited: uncited=%s" % uncited)

    # ---- docx ----
    if os.path.exists(DOCX):
        z = zipfile.ZipFile(DOCX)
        xml = z.read("word/document.xml").decode("utf-8")
        T = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", xml))).strip()
        body = md.split("## References")[0]
        paras = [p for p in re.split(r"\n\s*\n", body)
                 if p.strip() and not p.strip().startswith(("#", "|", "!"))]
        missing = [clean(p)[:80] for p in paras if len(clean(p)) > 20 and clean(p)[:40] not in T]
        check(not missing, "docx contains every body paragraph: missing=%d %s" % (len(missing), missing[:3]))
        rows = [l for l in md.split("\n") if l.startswith("|")
                and not set(l.replace("|", "").replace("-", "").strip()) == set()]
        cm = 0
        for l in rows:
            for c in [x.strip() for x in l.strip("|").split("|")]:
                if len(clean(c)) > 2 and clean(c) not in T:
                    cm += 1
        check(cm == 0, "docx contains every table cell: missing=%d" % cm)
        nimg = len(re.findall(r"<w:drawing", xml))
        check(nimg == 11, "docx inline images = %d (5 main + 6 appendix)" % nimg)
        check("https://github.com/DFR666/graph-icl-shift" in T, "docx data-availability link present")
    else:
        problems.append("docx not found")

    print()
    if problems:
        print("FAILED:", len(problems))
        for p in problems:
            print(" -", p)
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
