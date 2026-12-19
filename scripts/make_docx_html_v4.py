"""Build the v4 submission manuscript HTML from paper/DRAFT_V4.md,
paper/TABLES_V4.md, and the v4 figure files.

Run:  <python with markdown> scripts/make_docx_html_v2.py
Then: convert_doc.py --html paper/_build/manuscript_v4.html --output paper/D1_GraphICL_manuscript_v4.docx
"""
import html as H
import os
import re

import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
FIGDIR = os.path.join(ROOT, "outputs", "figures")
BUILD = os.path.join(PAPER, "_build")
os.makedirs(BUILD, exist_ok=True)

TITLE = ("When Does Graph Structure Hurt Graph In-Context Learning? "
         "A Signed Finite-Context Law and a Principled Fusion Rule")
AUTHORS = "Fengrui Dong<sup>1,*</sup>"
AFFIL = "<sup>1</sup> Shandong Agricultural University, Tai'an, Shandong, China"
CORR = ("<sup>*</sup> Corresponding author. E-mail: 2787840694@qq.com; "
        "ORCID: 0009-0003-2466-3765")

CSS = """
@page { size: A4; margin: 2.3cm 2.1cm 2.3cm 2.1cm; @bottom-center { content: counter(page); font-family: "Times New Roman", serif; font-size: 9pt; color: #666666; } }
body { font-family: "Times New Roman", serif; font-size: 11pt; color: #1a1a1a; line-height: 1.45; }
p.title { font-size: 16pt; font-weight: bold; text-align: center; line-height: 1.3; margin: 0 0 12pt 0; }
p.authors { font-size: 12pt; text-align: center; margin: 0 0 4pt 0; }
p.affil { font-size: 10.5pt; text-align: center; margin: 0 0 2pt 0; }
p.corr { font-size: 10pt; text-align: center; margin: 0 0 10pt 0; }
h2 { font-size: 13pt; font-weight: bold; margin: 14pt 0 6pt 0; page-break-after: avoid; }
h3 { font-size: 11.5pt; font-weight: bold; margin: 10pt 0 4pt 0; page-break-after: avoid; }
p { margin: 0 0 6pt 0; text-align: justify; }
table.tbl { border-collapse: collapse; width: 100%; margin: 4pt 0 10pt 0; font-size: 8pt; font-family: "Times New Roman", serif; }
p.tblcap { font-size: 9.5pt; font-weight: bold; text-align: left; margin: 10pt 0 3pt 0; page-break-after: avoid; color: #1a1a1a; }
table.tbl th { border-top: 1.2pt solid #1a1a1a; border-bottom: 0.8pt solid #1a1a1a; padding: 3pt 4pt; text-align: left; font-weight: bold; }
table.tbl td { border-bottom: 0.4pt solid #cccccc; padding: 2.2pt 4pt; text-align: left; vertical-align: top; }
table.tbl tr:last-child td { border-bottom: 1.2pt solid #1a1a1a; }
table.tbl.wide { font-size: 7pt; }
table.tbl.wide th, table.tbl.wide td { padding: 2pt 3pt; }
p.tblsub { font-size: 9pt; font-weight: bold; margin: 8pt 0 3pt 0; page-break-after: avoid; }
p.tblnote { font-size: 8.5pt; margin: 2pt 0 8pt 0; text-align: left; }
p.fig { text-align: center; margin: 10pt 0 2pt 0; page-break-after: avoid; }
p.figcap { font-size: 9.5pt; text-align: left; margin: 0 0 14pt 0; }
p.ref { font-size: 10pt; margin: 0 0 5pt 0; padding-left: 16pt; text-indent: -16pt; text-align: left; }
code { font-family: "Consolas", "Courier New", monospace; font-size: 9.5pt; }
"""


def inline_md(text):
    parts = H.escape(text).split("`")
    out = []
    for k, p in enumerate(parts):
        out.append("<code>%s</code>" % p if k % 2 else p)
    return "".join(out)


def table_html(cells, caption=None):
    head, body = cells[0], cells[1:]
    h = []
    if caption:
        h.append('<p class="tblcap">%s</p>' % H.escape(caption))
    h.append('<table class="%s">' % ("tbl wide" if len(head) >= 9 else "tbl"))
    h.append("<thead><tr>" + "".join("<th>%s</th>" % H.escape(c) for c in head) + "</tr></thead>")
    h.append("<tbody>")
    for r in body:
        r = (r + [""] * len(head))[:len(head)]
        h.append("<tr>" + "".join("<td>%s</td>" % H.escape(c) for c in r) + "</tr>")
    h.append("</tbody></table>")
    return "\n".join(h)


def parse_tables():
    lines = open(os.path.join(PAPER, "TABLES_V4.md"), encoding="utf-8").read().splitlines()
    blocks = []
    caption = None
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        m = re.match(r"^## (Table .+)$", s)
        if m:
            caption = m.group(1)
            i += 1
            continue
        if s.startswith("#"):
            i += 1
            continue
        mb = re.match(r"^\*\*(.+)\*\*$", s)
        if mb:
            inner = mb.group(1).strip()
            if inner.startswith("Table "):
                caption = inner
            else:
                blocks.append('<p class="tblsub">%s</p>' % inline_md(inner))
            i += 1
            continue
        if s.startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            rows = [r for r in block if not re.match(r"^\|[\s\-:|]+\|$", r)]
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            if cells:
                blocks.append(table_html(cells, caption))
                caption = None
            continue
        if s:
            blocks.append('<p class="tblnote">%s</p>' % inline_md(s))
        i += 1
    return blocks


def protect_math_stars(text):
    """Protect the math tokens b*, k*, lambda*, lambda_hat* from emphasis parsing."""
    return re.sub(r"(lambda_hat|lambda|b|k)\*", r"\1@@AST@@", text)


def parse_figures():
    txt = open(os.path.join(PAPER, "DRAFT_V4.md"), encoding="utf-8").read()
    m = re.search(r"## Figure captions\n(.*)$", txt, re.S)
    block = m.group(1) if m else ""
    figs = []
    for line in block.splitlines():
        mm = re.match(r"^\*\*Fig\. (\d+)\.\*\*\s*(.+)$", line.strip())
        if not mm:
            continue
        num, rest = mm.group(1), mm.group(2)
        fm = re.search(r"`outputs/figures/([^`]+?)\.pdf`", rest)
        if not fm:
            raise RuntimeError("figure file not found in caption " + num)
        cap = rest.split("Source:")[0].strip()
        path = os.path.join(FIGDIR, fm.group(1) + ".png").replace("\\", "/")
        if not os.path.exists(path):
            path = os.path.join(FIGDIR, fm.group(1) + ".pdf").replace("\\", "/")
        figs.append((int(num), path, cap))
    figs.sort()
    return figs


def build():
    d = open(os.path.join(PAPER, "DRAFT_V4.md"), encoding="utf-8").read()

    # drop the H1 title line and the trailing figure-caption block from the body
    body = re.sub(r"^# .*?\n", "", d, count=1)
    body = re.sub(r"\n---\n\n## Figure captions\n.*$", "\n", body, flags=re.S)

    # References: markdown paragraphs -> hanging indent
    md_html = markdown.markdown(protect_math_stars(body), extensions=["tables", "sane_lists"]).replace("@@AST@@", "*")
    idx = md_html.find("<h2>References</h2>")
    if idx >= 0:
        end = md_html.find("<h2>", idx + 5)
        seg = md_html[idx:end if end > 0 else len(md_html)]
        seg2 = seg.replace("<p>", '<p class="ref">')
        md_html = md_html[:idx] + seg2 + (md_html[end:] if end > 0 else "")

    tables = parse_tables()
    figs = parse_figures()
    fig_html = []
    for num, path, cap in figs:
        fig_html.append('<p class="fig"><img src="%s" width="600"></p>' % path)
        fig_html.append('<p class="figcap"><b>Fig. %d.</b> %s</p>' % (num, H.escape(cap)))

    tail = ['<h2>Tables</h2>'] + tables + ['<h2>Figures</h2>'] + fig_html
    head_html = "\n".join([
        '<p class="title">%s</p>' % H.escape(TITLE),
        '<p class="authors">%s</p>' % AUTHORS,
        '<p class="affil">%s</p>' % AFFIL,
        '<p class="corr">%s</p>' % CORR,
    ])
    doc = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>%s</title>
<style>%s</style>
</head>
<body>
%s
%s
%s
</body>
</html>
""" % (H.escape(TITLE), CSS, head_html, md_html, "\n".join(tail))
    out = os.path.join(BUILD, "manuscript_v4.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    n_tbl = sum(1 for t in tables if "<table" in t)
    print("wrote", out, "| table blocks:", n_tbl, "| figures:", len(figs))
    return out


if __name__ == "__main__":
    build()
