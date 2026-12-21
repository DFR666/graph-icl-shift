"""Assemble paper/TABLES_V4.md from TABLES_V3.md and the v4 table blocks.

Inserts the signed-law tables (3b, 3c, 3d) before Table 4 and the Reed98
table (14b) before Table 15.  Deterministic so the table file can be rebuilt
from the v3 tables and paper/v4_parts/.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
PARTS = os.path.join(PAPER, "v4_parts")


def main():
    s = open(os.path.join(PAPER, "TABLES_V3.md"), encoding="utf-8").read()
    block = open(os.path.join(PARTS, "tables_3bc.md"), encoding="utf-8").read().strip()
    assert "## Table 4." in s
    s = s.replace("## Table 4.", block + "\n\n## Table 4.", 1)
    block_e = open(os.path.join(PARTS, "tables_3e.md"), encoding="utf-8").read().strip()
    assert "## Table 4." in s
    s = s.replace("## Table 4.", block_e + chr(10) + chr(10) + "## Table 4.", 1)

    block2 = open(os.path.join(PARTS, "tables_14b.md"), encoding="utf-8").read().strip()
    assert "## Table 15." in s
    block3 = open(os.path.join(PARTS, "tables_14c.md"), encoding="utf-8").read().strip()
    block4 = open(os.path.join(PARTS, "tables_14d.md"), encoding="utf-8").read().strip()
    s = s.replace("## Table 15.", block2 + "\n\n" + block3 + "\n\n" + block4 + "\n\n## Table 15.", 1)
    assert s.count("the out-of-fold accuracy guard of Section 3.5") == 1
    s = s.replace("the out-of-fold accuracy guard of Section 3.5", "the out-of-fold accuracy guard described in Section 8.5", 1)
    block_9b = open(os.path.join(PARTS, "tables_9b.md"), encoding="utf-8").read().strip()
    assert "## Table 10." in s
    s = s.replace("## Table 10.", block_9b + "\n\n## Table 10.", 1)
    out = os.path.join(PAPER, "TABLES_V4.md")
    open(out, "w", encoding="utf-8").write(s)
    print("wrote", out, "chars", len(s))


if __name__ == "__main__":
    main()
