"""Build the v5 submission manuscript HTML from paper/DRAFT_V5.md (main tables and
figure images are inline) using the v4 stylesheet."""
import html as H
import os
import re

import markdown

import make_docx_html_v4 as v4

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = os.path.join(ROOT, "paper")
FIGDIR = os.path.join(ROOT, "outputs", "figures")
BUILD = os.path.join(PAPER, "_build")
os.makedirs(BUILD, exist_ok=True)

TITLE = ("When Does Graph Structure Hurt Graph In-Context Learning? "
         "A Semi-Empirical Signed Boundary and a Principled Fusion Rule")

# v5 overrides on top of the v4 stylesheet: tighter body leading and appendix typography
EXTRA_CSS = """
body { font-size: 10.5pt; line-height: 1.36; }
p { margin: 0 0 5pt 0; }
h2 { font-size: 12.5pt; margin: 11pt 0 5pt 0; }
h3 { font-size: 10.8pt; margin: 8pt 0 3pt 0; }
table.tbl { margin: 3pt 0 7pt 0; }
table.tbl td { padding: 1.8pt 4pt; }
p.tblcap { font-size: 9.3pt; margin: 7pt 0 2pt 0; }
p.tblnote { font-size: 8.2pt; margin: 2pt 0 6pt 0; }
p.fig { margin: 7pt 0 2pt 0; }
p.figcap { font-size: 9.3pt; margin: 0 0 9pt 0; }
p.ref { font-size: 9.2pt; line-height: 1.22; margin: 0 0 3.5pt 0; }
table.tbl.appx { font-size: 7pt; margin: 2pt 0 5pt 0; }
table.tbl.appx th, table.tbl.appx td { padding: 1.4pt 3pt; }
table.tbl.wide.appx { font-size: 6.5pt; }
table.tbl.wide.appx th, table.tbl.wide.appx td { padding: 1.2pt 2.5pt; }
"""


def build():
    d = open(os.path.join(PAPER, "DRAFT_V5.md"), encoding="utf-8").read()
    body = re.sub(r"^# .*?\n", "", d, count=1)
    md_html = markdown.markdown(v4.protect_math_stars(body),
                                extensions=["tables", "sane_lists"]).replace("@@AST@@", "*")

    # references hanging indent
    idx = md_html.find("<h2>References</h2>")
    if idx >= 0:
        end = md_html.find("<h2>", idx + 5)
        seg = md_html[idx:end if end > 0 else len(md_html)]
        seg2 = seg.replace("<p>", '<p class="ref">')
        md_html = md_html[:idx] + seg2 + (md_html[end:] if end > 0 else "")

    # captions
    md_html = re.sub(r"<p><strong>(Table [0-9A-Za-z]+\.)</strong>", r'<p class="tblcap"><strong>\1</strong>', md_html)
    md_html = re.sub(r"<p><strong>(Fig\. \d+\.)</strong>", r'<p class="figcap"><strong>\1</strong>', md_html)
    md_html = md_html.replace("<p><strong>Table B", '<p class="tblcap"><strong>Table B')

    # tables: add class and detect wide tables by column count
    def tbl_repl(m):
        t = m.group(0)
        ncol = t.split("<tr>")[1].count("<th>") if "<tr>" in t else 0
        cls = "tbl wide" if ncol >= 9 else "tbl"
        return t.replace("<table>", '<table class="%s">' % cls, 1)

    md_html = re.sub(r"<table>.*?</table>", tbl_repl, md_html, flags=re.S)

    # appendix B tables: smaller typography class
    ab = md_html.find("<h2>Appendix B")
    ac = md_html.find("<h2>Appendix C")
    if ab >= 0 and ac > ab:
        seg = md_html[ab:ac]
        seg = seg.replace('<table class="tbl wide">', '<table class="tbl wide appx">')
        seg = seg.replace('<table class="tbl">', '<table class="tbl appx">')
        md_html = md_html[:ab] + seg + md_html[ac:]

    # images -> absolute paths, fixed width (appendix C figures are smaller)
    def img_repl(m, width):
        name = m.group(1)
        png = os.path.join(FIGDIR, os.path.splitext(name)[0] + ".png").replace("\\", "/")
        return '<p class="fig"><img src="%s" width="%d"></p>' % (png, width)

    img_pat = r'<p><img alt="" src="outputs/figures/([^"]+)"\s*/?></p>'
    ac = md_html.find("<h2>Appendix C")
    if ac >= 0:
        main_part = re.sub(img_pat, lambda m: img_repl(m, 600), md_html[:ac])
        app_part = re.sub(img_pat, lambda m: img_repl(m, 470), md_html[ac:])
        md_html = main_part + app_part
    else:
        md_html = re.sub(img_pat, lambda m: img_repl(m, 600), md_html)

    head_html = "\n".join([
        '<p class="title">%s</p>' % H.escape(TITLE),
        '<p class="authors">%s</p>' % v4.AUTHORS,
        '<p class="affil">%s</p>' % v4.AFFIL,
        '<p class="corr">%s</p>' % v4.CORR,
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
</body>
</html>
""" % (H.escape(TITLE), v4.CSS + EXTRA_CSS, head_html, md_html)
    out = os.path.join(BUILD, "manuscript_v5.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    print("wrote", out, "chars", len(doc))
    return out


if __name__ == "__main__":
    build()
