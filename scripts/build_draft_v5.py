"""Assemble paper/DRAFT_V5.md (compressed main text) from paper/v5_parts,
the references of DRAFT_V4.md, and selected appendix tables relabelled B1..Bn.

Main text: abstract <= 250 words (structured), 10 sections, 8 tables, 5 figures.
Appendix A: proofs. Appendix B: additional tables (21). Appendix C: remaining figures (6).
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
PARTS = os.path.join(PAPER, "v5_parts")

TITLE = ("# When Does Graph Structure Hurt Graph In-Context Learning? "
         "A Semi-Empirical Signed Boundary and a Principled Fusion Rule")

KEYWORDS = ("**Keywords:** graph in-context learning; graph foundation models; "
            "finite-context estimation; structural bias; calibration; label propagation; node classification")

SECTIONS = [
    ("01_intro.md", "## 1. Introduction"),
    ("02_related.md", "## 2. Related Work"),
    ("03_setup.md", "## 3. Problem Setup and Protocol"),
    ("04_theory.md", "## 4. A Finite-Context Theory of Graph Structure in In-Context Learning"),
    ("05_synthetic.md", "## 5. Synthetic Evidence: The Semi-Empirical Signed Boundary"),
    ("06_clean.md", "## 6. Graph ICL versus Hardened Baselines on Seven Graphs"),
    ("07_shift.md", "## 7. Structural Shift and the L1 Artifact"),
    ("08_correction.md", "## 8. Training-Free Corrections: From a Grid Rule to a Principled Rule"),
    ("09_discussion.md", "## 9. Discussion and Limitations"),
    ("10_conclusion.md", "## 10. Conclusion"),
]

# appendix table relabelling: source heading in TABLES_V4.md -> (new label, keep note)
# Table 3e (real graphs), Table 9b top (per-method L1/L2) and Table A2 (paired shift stats)
# were promoted to the main text as Tables 3, 5 and 4, so they are not listed here.
APPENDIX = [
    ("Table 3.", "B1"), ("Table 3b.", "B2"), ("Table 3c.", "B3"), ("Table 3d.", "B4"),
    ("Table 6 (high).", "B5"), ("Table 6 (low).", "B6"), ("Table 7.", "B7"),
    ("Table 8.", "B8"), ("Table 9.", "B9"), ("Table 11.", "B10"),
    ("Table 10.", "B11"), ("Table 14.", "B12"), ("Table 14b.", "B13"), ("Table 14c.", "B14"),
    ("Table 14d.", "B15"), ("Table 15.", "B16"), ("Table 12.", "B17"), ("Table 13.", "B18"),
    ("Table A1.", "B19"), ("Table A3.", "B20"), ("Table A3b.", "B21"),
]
SECTION_FIX = {
    "Section 8.5": "Section 8.2", "Section 8.4": "Section 8.1", "Section 5.4": "Section 5",
    "Section 7.4": "Section 7.2", "Section 3.5": "Section 3.2", "Section 3.6": "Section 3.2",
}
TABLE_FIX = {"Table 14": "Table B14", "Table 15": "Table B18", "Table 12": "Table B19",
             "Table 13": "Table B20", "Table 11": "Table B11", "Table 3e": "Table B5",
             "Table 3d": "Table B4", "Table 3c": "Table B3", "Table 3b": "Table B2",
             "Table 14b": "Table B15", "Table 14c": "Table B16", "Table 14d": "Table B17",
             "Table 9b": "Table B12", "Table 9": "Table B10", "Table 8": "Table B9",
             "Table 7": "Table B8", "Table 10": "Table B13"}


def load(name):
    return open(os.path.join(PARTS, name), encoding="utf-8").read().strip()


def parse_v4_tables():
    txt = open(os.path.join(PAPER, "TABLES_V4.md"), encoding="utf-8").read()
    blocks = {}
    cur = None
    buf = []
    for line in txt.splitlines():
        m = re.match(r"^## (Table .+)$", line.strip())
        if not m:
            m = re.match(r"^\*\*(Table .+?)\*\*$", line.strip())
        if m:
            if cur:
                blocks[cur] = "\n".join(buf).strip()
            cur = m.group(1)
            buf = []
        elif cur is not None:
            buf.append(line)
    if cur:
        blocks[cur] = "\n".join(buf).strip()
    return blocks


def clean_note(text):
    # drop source paths and experiment identifiers carried over from the technical report
    text = re.sub(r"\s*Source:.*$", "", text, flags=re.M)
    text = re.sub(r"`outputs/[^`]*`", "", text)
    text = re.sub(r"outputs/\S+", "", text)
    for a, b in [("E25 reruns", "the L2 rerun"), ("E6 + E7", "the hardened suite"),
                 ("E6b, 64 cells", "the hardened run, 64 cells"), ("E3 protocol", "the fixed-protocol run"),
                 ("E3 (fixed protocol)", "fixed protocol"), ("E6b (hardened)", "hardened"),
                 ("| E3 |", "| fixed protocol |"), ("fitted on E11", "fitted on the CSBM grid"),
                 ("from E11", "from the CSBM grid"), ("on E17", "on the independent grid"),
                 ("on E11", "on the CSBM grid"), ("in E11", "on the CSBM grid")]:
        text = text.replace(a, b)
    text = re.sub(r"\(E\d+[a-z]?:\s*([^)]*)\)", r"(\1)", text)
    text = re.sub(r"\s*\(E\d+[a-z]?\)", "", text)
    text = re.sub(r"\bE\d+[a-z]?\b", "", text)
    text = re.sub(r"  +", " ", text)
    for a, b in SECTION_FIX.items():
        text = text.replace(a, b)
    # longest keys first so Table 14b is not eaten by Table 14
    for a in sorted(TABLE_FIX, key=len, reverse=True):
        text = re.sub(re.escape(a) + r"(?!\d)", TABLE_FIX[a], text)
    return text


def main():
    parts = [TITLE, "", "## Abstract", "", load("00_abstract.md"), "", KEYWORDS, ""]
    for fname, header in SECTIONS:
        parts += [header, "", load(fname), ""]
    parts += [load("declarations.md"), ""]
    v4 = open(os.path.join(PAPER, "DRAFT_V4.md"), encoding="utf-8").read()
    refs = v4.split("## References")[1].split("## Figure captions")[0].strip()
    parts += ["## References", "", refs, ""]
    parts += [load("appendix_a_proofs.md"), ""]

    tables = parse_v4_tables()
    by_key = {}
    for cap, body in tables.items():
        for prefix, label in APPENDIX:
            if cap.startswith(prefix):
                by_key[label] = (cap, body)
                break
    parts += ["## Appendix B. Additional tables", ""]
    for prefix, label in APPENDIX:
        if label not in by_key:
            raise RuntimeError("missing appendix table " + label)
        cap, body = by_key[label]
        rest = clean_note(cap[len(prefix):].strip())
        body = clean_note(body)
        parts += [f"## Table {label}. {rest}", "", body, ""]

    figcaps = v4.split("## Figure captions")[1].strip()
    lines = []
    idx = 0
    for line in figcaps.splitlines():
        m = re.match(r"^\*\*Fig\. (\d+)\.\*\*\s*(.+)$", line.strip())
        if m:
            num = int(m.group(1))
            # 9 and 10 become main Figs. 5 and 1; 4 and 7 are promoted as main Figs. 2 and 3
            if num in (4, 7, 9, 10):
                continue
            cap = m.group(2).split("Source:")[0].strip()
            fm = re.search(r"`outputs/figures/([^`]+?)\.pdf`", line)
            if not fm:
                raise RuntimeError("figure file not found for Fig. " + str(num))
            idx += 1
            lines.append("![](outputs/figures/%s.png)" % fm.group(1))
            lines.append("")
            lines.append(f"**Figure B{idx}.** {cap}")
            lines.append("")
    parts += ["## Appendix C. Additional figures", ""] + lines + [""]

    out = os.path.join(PAPER, "DRAFT_V5.md")
    s = "\n".join(parts)
    open(out, "w", encoding="utf-8").write(s)
    print("wrote", out, "chars", len(s))


if __name__ == "__main__":
    main()
