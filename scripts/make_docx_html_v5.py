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

    # images -> absolute paths, fixed width
    def img_repl(m):
        name = m.group(1)
        png = os.path.join(FIGDIR, os.path.splitext(name)[0] + ".png").replace("\\", "/")
        return '<p class="fig"><img src="%s" width="600"></p>' % png

    md_html = re.sub(r'<p><img alt="" src="outputs/figures/([^"]+)"\s*/?></p>', img_repl, md_html)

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
""" % (H.escape(TITLE), v4.CSS, head_html, md_html)
    out = os.path.join(BUILD, "manuscript_v5.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    print("wrote", out, "chars", len(doc))
    return out


if __name__ == "__main__":
    build()
