"""Helpers for building academic .docx manuscripts with native OMML equations.

Provides a tiny OMML (Office Math Markup Language) builder so that numbered
equations appear as real Word equation objects (editable, Cambria Math), and
document-level helpers (styled headings, paragraphs, tables, figures,
captions) matching APA-like journal formatting.
"""
from __future__ import annotations

import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

# ---------------------------------------------------------------------------
# OMML builder primitives
# ---------------------------------------------------------------------------

def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def r(text: str, sty: str = "") -> str:
    """A math run; sty can include 'p' (plain/roman) or 'bi'."""
    rpr = ""
    if "p" in sty:
        rpr = f'<m:rPr><m:sty m:val="p"/></m:rPr>'
    return f"<m:r>{rpr}<m:t xml:space=\"preserve\">{esc(text)}</m:t></m:r>"


def sub(base: str, subscript: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{subscript}</m:sub></m:sSub>"


def sup(base: str, superscript: str) -> str:
    """Build a superscript expression; a blank base is not a valid OMML script."""
    if not _has_math_text(base):
        raise ValueError("Superscript base cannot be empty; attach the exponent to its base symbol.")
    if not _has_math_text(superscript):
        return base
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{superscript}</m:sup></m:sSup>"


def _has_math_text(fragment: str) -> bool:
    """Return whether an OMML fragment contains visible math text."""
    import re
    from html import unescape
    texts = re.findall(r"<m:t(?:\s+[^>]*)?>(.*?)</m:t>", fragment, flags=re.S)
    return bool("".join(unescape(t) for t in texts).strip())


def subsup(base: str, subscript: str, superscript: str) -> str:
    return (
        f"<m:sSubSup><m:e>{base}</m:e><m:sub>{subscript}</m:sub>"
        f"<m:sup>{superscript}</m:sup></m:sSubSup>"
    )


def frac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def nary(chr_: str, lower: str, upper: str, body: str) -> str:
    """Build a large-operator expression without empty placeholder boxes.

    For sums/products with a lower limit only, use a normal subscripted
    operator instead of OMML's n-ary construct: LibreOffice may render an
    absent upper limit as a visible empty square. Use true under/over limits
    only when an upper limit is explicitly provided.
    """
    if not _has_math_text(upper):
        return (
            f"<m:sSub><m:e>{r(chr_)}</m:e><m:sub>{lower}</m:sub></m:sSub>"
            f"{body}"
        )
    return (
        f'<m:nary><m:naryPr><m:chr m:val="{chr_}"/><m:limLoc m:val="undOvr"/></m:naryPr>'
        f"<m:sub>{lower}</m:sub><m:sup>{upper}</m:sup><m:e>{body}</m:e></m:nary>"
    )


def d(content: str, left: str = "(", right: str = ")") -> str:
    return (
        f'<m:d><m:dPr><m:begChr m:val="{left}"/><m:endChr m:val="{right}"/></m:dPr>'
        f"<m:e>{content}</m:e></m:d>"
    )


def omath(*elements: str) -> str:
    return f"<m:oMath>{''.join(elements)}</m:oMath>"


def omath_para(omath_xml: str) -> str:
    """A display equation wrapped in its own centered paragraph (oMathPara).

    ``omath_xml`` may either be raw OMML elements or an already-wrapped
    ``<m:oMath>...</m:oMath>`` (the wrapper is stripped to avoid illegal
    nesting of oMath inside oMath).
    """
    inner = omath_xml
    if inner.startswith("<m:oMath>") and inner.endswith("</m:oMath>"):
        inner = inner[len("<m:oMath>") : -len("</m:oMath>")]
    return f"<m:oMathPara><m:oMath>{inner}</m:oMath></m:oMathPara>"


# ---------------------------------------------------------------------------
# document-level helpers
# ---------------------------------------------------------------------------

def _register_math_namespace(doc):
    """Ensure the m namespace is declared on the document root."""
    root = doc.element
    already = any(ns == M_NS for _, ns in root.nsmap.items())
    if not already:
        from lxml import etree

        etree.register_namespace("m", M_NS)


def add_equation(doc, omath_xml: str, number: str = "") -> None:
    """Insert a display equation, centered, with an equation number flush right."""
    para = doc.add_paragraph()
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ppr = para._p.get_or_add_pPr()
    # tabs: center at 3.25", right at 6.5"
    from docx.oxml import OxmlElement

    tabs = OxmlElement("w:tabs")
    for pos, al in [("3250", "center"), ("6520", "right")]:
        tab = OxmlElement("w:tab")
        tab.set(qn("w:val"), al)
        tab.set(qn("w:pos"), pos)
        tabs.append(tab)
    ppr.append(tabs)
    para.add_run("\t")
    # insert oMathPara XML
    from lxml import etree

    xml = omath_para(omath_xml)
    element = etree.fromstring(
        f'<root xmlns:m="{M_NS}" xmlns:w="{W_NS}">{xml}</root>'
    )
    for child in element:
        para._p.append(child)
    if number:
        run = para.add_run("\t(" + number + ")")
        run.font.size = Pt(11)


def add_inline_math(paragraph, omath_xml: str) -> None:
    """Append an inline equation to an existing paragraph.

    ``omath_xml`` may either be raw OMML elements or an already-wrapped
    ``<m:oMath>...</m:oMath>``.
    """
    from lxml import etree

    content = omath_xml
    if not (content.startswith("<m:oMath>") and content.endswith("</m:oMath>")):
        content = omath(content)
    element = etree.fromstring(
        f'<root xmlns:m="{M_NS}" xmlns:w="{W_NS}">{content}</root>'
    )
    for child in element:
        paragraph._p.append(child)


def rich_text(par, segments):
    """Add text with inline math.

    segments: list of ('t', text) for plain text or ('m', omath_xml) for math.
    """
    for kind, content in segments:
        if kind == "t":
            par.add_run(content)
        else:
            add_inline_math(par, content)


def setup_document() -> Document:
    doc = Document()
    # base styles: Times New Roman 12, double spacing-ish 1.5, justified body
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    pf = style.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(6)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.get_or_add_rFonts()
    rfonts.set(qn("w:eastAsia"), "Times New Roman")
    for hname, size in [("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 12)]:
        hs = doc.styles[hname]
        hs.font.name = "Times New Roman"
        hs.font.size = Pt(size)
        hs.font.color.rgb = RGBColor(0, 0, 0)
        hs.font.bold = True
    # margins 1 inch
    for section in doc.sections:
        section.left_margin = Inches(1)
        section.right_margin = Inches(1)
        section.top_margin = Inches(1)
        section.bottom_margin = Inches(1)
    return doc


def h1(doc, text):
    p = doc.add_heading(text, level=1)
    return p


def h2(doc, text):
    return doc.add_heading(text, level=2)


def h3(doc, text):
    return doc.add_heading(text, level=3)


def body(doc, segments=None, text=None, align="justify", italic=False, size=12):
    p = doc.add_paragraph()
    if align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    elif align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "left":
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    if segments:
        rich_text(p, segments)
    elif text is not None:
        run = p.add_run(text)
        run.italic = italic
        run.font.size = Pt(size)
    return p


def bullets(doc, items, level=0):
    for it in items:
        p = doc.add_paragraph(style="List Bullet" if level == 0 else "List Bullet 2")
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if isinstance(it, tuple):
            rich_text(p, it)
        else:
            p.add_run(it)


def caption(doc, text, above=False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(10)
    p.paragraph_format.space_after = Pt(10)
    return p


def figure(doc, path, width_inches=5.8, cap=None, number=None):
    if os.path.exists(path):
        doc.add_picture(path, width=Inches(width_inches))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    if cap:
        label = f"Figure {number}. " if number else ""
        caption(doc, label + cap)


def table(doc, header, rows, widths=None, cap=None, number=None, font_size=8.5):
    if cap:
        label = f"Table {number}. " if number else ""
        p = caption(doc, label + cap)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, htxt in enumerate(header):
        cell = t.cell(0, j)
        cell.text = ""
        run = cell.paragraphs[0].add_run(str(htxt))
        run.bold = True
        run.font.size = Pt(font_size)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            run = cell.paragraphs[0].add_run(str(val))
            run.font.size = Pt(font_size)
    if widths:
        for j, w in enumerate(widths):
            for i in range(len(rows) + 1):
                t.cell(i, j).width = Inches(w)
    doc.add_paragraph()
    return t


def title_page(doc, title, subtitle=None, authors="Author One, Author Two, Author Three",
               affiliation="Department of Psychological Methods, University of Amsterdam",
               corresponding="[Name], [Postal address]. Email: [email]. ORCID: [0000-0000-0000-0000].",
               note=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(title)
    run.bold = True
    run.font.size = Pt(16)
    if subtitle:
        p2 = doc.add_paragraph()
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p2.add_run(subtitle)
        run.font.size = Pt(13)
    for text in (authors, affiliation, corresponding):
        if not text:
            continue
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.font.size = Pt(11)
    if note:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(note)
        run.italic = True
        run.font.size = Pt(10)
    doc.add_page_break()


def keywords(doc, kws):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run("Keywords: ")
    run.italic = True
    p.add_run("; ".join(kws))


def code_block(doc, code: str, caption: str = None):
    """Insert a code block with monospace font and light shading."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

    if caption:
        cp = doc.add_paragraph()
        run = cp.add_run(caption)
        run.italic = True
        run.font.size = Pt(9.5)
    for line in code.rstrip("\n").split("\n"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.left_indent = Inches(0.25)
        # light gray shading
        ppr = p._p.get_or_add_pPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "F2F2F2")
        ppr.append(shd)
        run = p.add_run(line if line else " ")
        run.font.name = "Consolas"
        run.font.size = Pt(9)
        run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
