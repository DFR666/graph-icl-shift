"""Assemble paper/DRAFT_V3.md from paper/DRAFT_V2.md and the v3 parts.

Sections are renumbered and table/figure references are remapped so that the
new theory-first structure keeps citation order:
  4 Theory (Prop 1-4) | 5 Synthetic evidence (discriminant, phase diagram,
  efficiency) | 6 Real-graph benchmark | 7 Shift | 8 Training-free correction
  (grid rule, plug-in rule, second backbone) | 9 Discussion | 10 Conclusion.

Run:  <python> scripts/build_draft_v3.py
"""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
PARTS = os.path.join(PAPER, "v3_parts")

SEC_MAP = [
    ("Sections 4.2-4.3", "Sections 4.1 and 6.2"),
    ("Section 5.4", "Section 7.4"),
    ("Section 5.2", "Section 7.2"),
    ("Section 5.3", "Section 7.3"),
    ("Section 4.2", "Section 4.1"),
    ("Section 4.1", "Section 6.1"),
    ("Section 6.2", "Section 8.2"),
    ("Section 6", "Section 8"),
    ("Section 5", "Section 7"),
]
TBL_MAP = {"1": "5", "2": "6", "3": "1", "3b": "2", "4": "7", "5": "8",
           "5b": "9", "6": "10", "7": "11", "8": "12", "9": "13"}
FIG_MAP = {"1": "4", "2": "1", "3": "5", "4": "6", "5": "7", "6": "8"}

SEC4_INTRO = (
    "This section develops the theory in three steps. Section 4.1 states the "
    "first-moment discriminant of a known-mean CSBM. Section 4.2 adds the "
    "finite context and derives the variance of a plug-in prototype classifier, "
    "which yields a closed-form reference for the structure gain as a function "
    "of the homophily h, the number of classes C, and the budget k. Section 4.3 "
    "derives the fusion weight that a training-free correction should use, "
    "given two posteriors and a context from which to estimate it."
)

SEC5_INTRO = (
    "We test the propositions in the order in which they were stated: first the "
    "discriminant on CSBM grids with a fixed budget, then the finite-context "
    "law on a full (C, k, h, s) grid, and finally the efficiency factor that "
    "connects the law to the correction studied in Section 8."
)


def renumber(text):
    """Remap section, table and figure references of an old v2 segment."""
    for old, new in SEC_MAP:
        text = text.replace(old, "@@" + new.replace(" ", "_") + "@@")
    # restore section tokens
    for old, new in SEC_MAP:
        text = text.replace("@@" + new.replace(" ", "_") + "@@", new)

    def tbl(m):
        key = m.group(1) + m.group(2)
        return "Table " + TBL_MAP.get(key, key)

    def fig(m):
        return "Fig. " + FIG_MAP.get(m.group(1), m.group(1))

    text = re.sub(r"Table (\d+)([a-z]?)", tbl, text)
    text = re.sub(r"Fig\. (\d+)", fig, text)
    return text


def strip_tail(block):
    while block and block[-1].strip() in ("", "---"):
        block.pop()
    return block


def strip_head(block):
    while block and block[0].strip() == "":
        block.pop(0)
    return block


def load(name):
    return open(os.path.join(PARTS, name), encoding="utf-8").read().strip()


def main():
    lines = open(os.path.join(PAPER, "DRAFT_V2.md"), encoding="utf-8").read().splitlines()

    def idx(prefix):
        for i, ln in enumerate(lines):
            if ln.startswith(prefix):
                return i
        raise RuntimeError("anchor not found: " + prefix)

    L1 = idx("## 2. Related Work")
    L2 = idx("## 3. Problem Setup and Protocol")
    L3 = idx("## 4. Structural Bias")
    L4 = idx("### 4.1 Graph ICL versus hardened baselines")
    L5 = idx("### 4.2 The discriminant: two propositions")
    L6 = idx("Table 3 and Fig. 2 report the CSBM results")
    L7 = idx("### 4.3 The discriminant on real graphs")
    L8 = idx("## 5. Structural Shift")
    L9 = idx("## 6. Training-Free Corrections")
    L10 = idx("### 6.5 Negative result")
    L11 = idx("## 7. Discussion and Limitations")
    L13 = idx("## Declarations")
    L14 = idx("## References")
    L15 = idx("## Figure captions")

    related = lines[L1:L2]
    setup = lines[L2:L3]
    benchmark_body = strip_tail(strip_head(lines[L4 + 1:L5]))
    props_body = strip_tail(lines[L5 + 1:L6])
    csbm_emp = strip_tail(lines[L6:L7])
    real_body = strip_tail(strip_head(lines[L7 + 1:L8]))
    shift = strip_tail(lines[L8:L9])
    fixes_a = strip_tail(strip_head(lines[L9 + 1:L10]))
    fixes_b = strip_tail(strip_head(lines[L10:L11]))
    declarations = strip_tail(lines[L13:L14])
    references = strip_tail(lines[L14:L15])

    # ---- renumber old segments ----
    related = renumber("\n".join(related)).splitlines()
    setup = renumber("\n".join(setup)).splitlines()
    benchmark_body = renumber("\n".join(benchmark_body)).splitlines()
    props_body = renumber("\n".join(props_body)).splitlines()
    csbm_emp = renumber("\n".join(csbm_emp)).splitlines()
    real_body = renumber("\n".join(real_body)).splitlines()
    shift = renumber("\n".join(shift)).splitlines()
    fixes_a = renumber("\n".join(fixes_a)).splitlines()
    fixes_b = renumber("\n".join(fixes_b)).splitlines()
    fb_txt = "\n".join(fixes_b)
    old_end = ("This boundary is itself a result about graph ICL: the method's failures under "
               "small budgets are information failures of the context, not decision-rule failures "
               "that a post-hoc layer can repair.")
    new_end = (old_end + " Proposition 4 and Section 8.5 add that the decision to fuse need not "
               "be a threshold rule at all: a single cross-fitted scalar, computed from the same "
               "out-of-fold predictions that the grid rule uses, decides both whether and how much "
               "to fuse, and on the WebKB cells it abstains by itself where the trigger-free grid "
               "rule commits to a wrong weight.")
    assert old_end in fb_txt
    fixes_b = fb_txt.replace(old_end, new_end).splitlines()
    declarations = renumber("\n".join(declarations)).splitlines()

    # ---- headings of the shifted sections ----
    shift[0] = "## 7. Structural Shift: Where Does Graph ICL Break?"
    shift = [re.sub(r"^### 5\.(\d)", r"### 7.\1", ln) for ln in shift]
    fixes_a = [re.sub(r"^### 6\.(\d)", r"### 8.\1", ln) for ln in fixes_a]
    fixes_b = [re.sub(r"^### 6\.(\d)", r"### 8.\1", ln) for ln in fixes_b]
    fixes_b = [re.sub(r"^### 8\.5 ", "### 8.7 ", ln) for ln in fixes_b]
    fixes_b = [re.sub(r"^### 8\.6 ", "### 8.8 ", ln) for ln in fixes_b]

    out = []
    out.append(load("01_front.md"))
    out.append("\n---\n")
    related_txt = "\n".join(related)
    old_pos = ("We ask which structural properties make graph ICL work (with a formal "
               "discriminant), how it degrades when those properties shift (with hardened "
               "baselines and paired tests), and whether training-free corrections can extend "
               "its operating envelope (with an a priori trigger, a cross-validated variant, "
               "and matched controls).")
    new_pos = ("We ask which structural properties make graph ICL work and how the finite "
               "context changes the answer (with a finite-context law and a CSBM phase "
               "diagram), how it degrades when those properties shift (with hardened baselines "
               "and paired tests), and which training-free correction follows from the law "
               "(with a Brier-optimal fusion weight, a plug-in estimate, and matched controls).")
    assert old_pos in related_txt
    related_txt = related_txt.replace(old_pos, new_pos)
    old_th = ("The analysis is complementary to depth-based results because the graph ICL "
              "backbone does not train on the target graph and its context is small.")
    new_th = ("The analysis is complementary to depth-based results because the graph ICL "
              "backbone does not train on the target graph and its context is small. "
              "Proposition 3 adds the finite-context prototype variance, and Proposition 4 "
              "characterizes how much weight a propagation posterior should receive.")
    assert old_th in related_txt
    related_txt = related_txt.replace(old_th, new_th)
    out.append(related_txt)
    out.append("\n---\n")
    out.append("\n".join(setup))
    out.append(load("03b_setup_add.md"))
    out.append("\n---\n")
    out.append("## 4. A Finite-Context Theory of Graph Structure in In-Context Learning\n")
    out.append(SEC4_INTRO)
    out.append("### 4.1 The neighbor-mean discriminant: two propositions\n")
    out.append("\n".join(props_body))
    out.append(load("04b_theory_new.md"))
    out.append("\n---\n")
    out.append("## 5. Synthetic Evidence: The Discriminant and the Finite-Context Law\n")
    out.append(SEC5_INTRO)
    out.append("### 5.1 The discriminant on CSBM grids\n")
    out.append("\n".join(csbm_emp))
    out.append(load("05b_phase.md"))
    out.append("\n---\n")
    out.append("## 6. Graph ICL versus Hardened Baselines on Seven Graphs\n")
    out.append("### 6.1 Clean accuracy under two budgets\n")
    out.append("\n".join(benchmark_body))
    out.append("### 6.2 The discriminant on real graphs\n")
    out.append("\n".join(real_body))
    out.append("\n---\n")
    out.append("\n".join(shift))
    out.append("\n---\n")
    out.append("## 8. Training-Free Corrections: From a Grid Rule to a Principled Rule\n")
    out.append("\n".join(fixes_a))
    out.append(load("08b_e12.md"))
    out.append(load("08c_e13.md"))
    out.append("\n".join(fixes_b))
    out.append("\n---\n")
    out.append(load("09_discussion.md"))
    out.append("\n---\n")
    out.append(load("10_conclusion.md"))
    out.append("\n---\n")
    out.append("\n".join(declarations))
    out.append("\n---\n")
    out.append("\n".join(references))
    out.append("\n---\n")
    out.append(load("figcaps.md"))

    doc = "\n\n".join(out)
    doc = re.sub(r"\n{3,}", "\n\n", doc)
    dst = os.path.join(PAPER, "DRAFT_V3.md")
    with open(dst, "w", encoding="utf-8") as f:
        f.write(doc + "\n")
    words = len(re.findall(r"\b\w+\b", doc))
    print("wrote", dst, "| chars", len(doc), "| words", words)


if __name__ == "__main__":
    main()
