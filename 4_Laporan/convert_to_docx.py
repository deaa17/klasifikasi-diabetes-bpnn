"""Convert ``laporan_bab1_bab2.md`` into an academic monochrome Word (.docx) report.

Generates ``Laporan_Project3_DataScience_BAB1_BAB2.docx`` using ``python-docx``
and native Office Math Markup Language (OMML) XML without external Pandoc
dependencies, preserving 100% of text, formulas, tables, and IEEE citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

SOURCE_MD = Path("laporan_bab1_bab2.md")
OUTPUT_DOCX = Path("Laporan_Project3_DataScience_BAB1_BAB2.docx")

BLACK = RGBColor(0x00, 0x00, 0x00)
BODY_FONT = "Times New Roman"
MATH_FONT = "Cambria Math"

M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"

TABLE_WIDTHS_CM: dict[str, list[float]] = {
    "2.1": [0.80, 3.85, 2.65, 5.05, 1.65],  # sum = 14.00 cm
    "2.2": [0.80, 2.25, 3.35, 3.80, 3.80],  # sum = 14.00 cm
}

GREEK_AND_SYMBOLS: dict[str, str] = {
    "alpha": "\u03B1",
    "beta": "\u03B2",
    "gamma": "\u03B3",
    "delta": "\u03B4",
    "eta": "\u03B7",
    "theta": "\u03B8",
    "lambda": "\u03BB",
    "mu": "\u03BC",
    "sigma": "\u03C3",
    "ge": "\u2265",
    "geq": "\u2265",
    "le": "\u2264",
    "leq": "\u2264",
    "times": "\u00D7",
    "cdot": "\u00B7",
    "leftarrow": "\u2190",
    "rightarrow": "\u2192",
    "approx": "\u2248",
    "in": "\u2208",
    "mid": "\u2223",
    "partial": "\u2202",
    "dots": "\u2026",
    "ldots": "\u2026",
    "infty": "\u221E",
    "pm": "\u00B1",
    "neq": "\u2260",
    "%": "%",
    "{": "{",
    "}": "}",
    ",": " ",
    ";": "  ",
    "quad": "   ",
    "qquad": "      ",
}

UPRIGHT_FUNCS = {"max", "min", "log", "exp", "sin", "cos", "lim"}

# Code identifiers kept upright in tables or prose (binary codes remain upright).
UPRIGHT_CODE_TOKENS = {"0", "1"}


# ---------------------------------------------------------------------------
# XML & Styling Helpers
# ---------------------------------------------------------------------------


def make_m(tag: str, **attrs: str) -> OxmlElement:
    """Create an OMML element in the Office Math namespace."""
    el = OxmlElement(f"m:{tag}")
    for key, val in attrs.items():
        el.set(f"{{{M_NS}}}{key}", val)
    return el


def set_run_font(
    run,
    *,
    font_name: str = BODY_FONT,
    size_pt: float = 12,
    bold: bool | None = None,
    italic: bool | None = None,
    color: RGBColor = BLACK,
    superscript: bool = False,
    subscript: bool = False,
) -> None:
    """Apply explicit monochrome font attributes without theme-font fallback."""
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.color.rgb = color
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if superscript:
        run.font.superscript = True
    if subscript:
        run.font.subscript = True

    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), font_name)
    for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:csTheme", "w:eastAsiaTheme"):
        if qn(theme_attr) in rfonts.attrib:
            del rfonts.attrib[qn(theme_attr)]


def set_style_font(style, font_name: str, size_pt: float, *, bold: bool = False) -> None:
    """Configure a Word style's font cleanly in black Times New Roman."""
    style.font.name = font_name
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    style.font.italic = False
    style.font.color.rgb = BLACK
    rpr = style._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), font_name)
    for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:csTheme", "w:eastAsiaTheme"):
        if qn(theme_attr) in rfonts.attrib:
            del rfonts.attrib[qn(theme_attr)]
    color_el = rpr.find(qn("w:color"))
    if color_el is None:
        color_el = OxmlElement("w:color")
        rpr.append(color_el)
    color_el.set(qn("w:val"), "000000")
    if qn("w:themeColor") in color_el.attrib:
        del color_el.attrib[qn("w:themeColor")]


def configure_styles_and_page(doc: Document) -> None:
    """Set A4 paper, 4/3/3/3 cm margins, monochrome styles, and footer page numbers."""
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(4.0)
    section.top_margin = Cm(3.0)
    section.right_margin = Cm(3.0)
    section.bottom_margin = Cm(3.0)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)
    section.different_first_page_header_footer = True

    # Ensure first-page footer (Cover Page) stays blank.
    fp_footer = section.first_page_footer
    if fp_footer.paragraphs:
        fp_footer.paragraphs[0].text = ""

    # Regular pages footer: right-aligned page number in Times New Roman 11 pt.
    footer = section.footer
    fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)
    add_page_number_field(fp, size_pt=11)

    styles = doc.styles

    normal = styles["Normal"]
    set_style_font(normal, BODY_FONT, 12, bold=False)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    h1 = styles["Heading 1"]
    set_style_font(h1, BODY_FONT, 14, bold=True)
    h1.paragraph_format.line_spacing = 1.15
    h1.paragraph_format.space_before = Pt(0)
    h1.paragraph_format.space_after = Pt(18)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.first_line_indent = Cm(0)
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.page_break_before = True

    h2 = styles["Heading 2"]
    set_style_font(h2, BODY_FONT, 12, bold=True)
    h2.paragraph_format.line_spacing = 1.5
    h2.paragraph_format.space_before = Pt(12)
    h2.paragraph_format.space_after = Pt(6)
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.first_line_indent = Cm(0)
    h2.paragraph_format.keep_with_next = True


def add_page_number_field(paragraph, *, size_pt: float = 11) -> None:
    """Insert a standard OOXML PAGE field cleanly formatted in black."""
    for fld_type in ("begin", "instr", "separate", "placeholder", "end"):
        run = paragraph.add_run()
        set_run_font(run, size_pt=size_pt)
        if fld_type == "begin":
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), "begin")
            run._r.append(fld)
        elif fld_type == "instr":
            instr = OxmlElement("w:instrText")
            instr.set(f"{{{XML_NS}}}space", "preserve")
            instr.text = " PAGE "
            run._r.append(instr)
        elif fld_type == "separate":
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), "separate")
            run._r.append(fld)
        elif fld_type == "placeholder":
            run.text = "1"
        else:
            fld = OxmlElement("w:fldChar")
            fld.set(qn("w:fldCharType"), "end")
            run._r.append(fld)


class ListNumberingManager:
    """Creates independent Word numbering definitions so each list starts at 1."""

    def __init__(self, doc: Document) -> None:
        self._doc = doc
        self._numbering = doc.part.numbering_part.numbering_definitions._numbering
        self._next_id = self._compute_next_id()
        self._ordered_abs_id = self._register_abstract(ordered=True)
        self._bullet_abs_id = self._register_abstract(ordered=False)

    def _compute_next_id(self) -> int:
        existing = [
            int(el.get(qn("w:abstractNumId")))
            for el in self._numbering.findall(qn("w:abstractNum"))
        ] + [
            int(el.get(qn("w:numId")))
            for el in self._numbering.findall(qn("w:num"))
        ]
        return max(existing, default=0) + 1

    def _register_abstract(self, *, ordered: bool) -> int:
        abs_id = self._next_id
        self._next_id += 1
        num_fmt = "decimal" if ordered else "bullet"
        lvl_text = "%1." if ordered else "\u2022"
        font_name = BODY_FONT
        xml = (
            f'<w:abstractNum {nsdecls("w")} w:abstractNumId="{abs_id}">'
            f'  <w:multiLevelType w:val="singleLevel"/>'
            f'  <w:lvl w:ilvl="0">'
            f'    <w:start w:val="1"/>'
            f'    <w:numFmt w:val="{num_fmt}"/>'
            f'    <w:lvlText w:val="{lvl_text}"/>'
            f'    <w:lvlJc w:val="left"/>'
            f'    <w:pPr><w:ind w:left="397" w:hanging="397"/></w:pPr>'
            f'    <w:rPr>'
            f'      <w:rFonts w:ascii="{font_name}" w:hAnsi="{font_name}" w:cs="{font_name}"/>'
            f'      <w:color w:val="000000"/>'
            f'      <w:sz w:val="24"/><w:szCs w:val="24"/>'
            f'    </w:rPr>'
            f'  </w:lvl>'
            f'</w:abstractNum>'
        )
        # Insert abstractNum before any <w:num> elements per OOXML schema order.
        first_num = self._numbering.find(qn("w:num"))
        abs_el = parse_xml(xml)
        if first_num is not None:
            first_num.addprevious(abs_el)
        else:
            self._numbering.append(abs_el)
        return abs_id

    def new_num_id(self, *, ordered: bool) -> int:
        """Allocate a fresh <w:num> instance restarting at 1."""
        num_id = self._next_id
        self._next_id += 1
        abs_id = self._ordered_abs_id if ordered else self._bullet_abs_id
        override = (
            '  <w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride>'
            if ordered
            else ""
        )
        num_xml = (
            f'<w:num {nsdecls("w")} w:numId="{num_id}">'
            f'  <w:abstractNumId w:val="{abs_id}"/>'
            f"{override}"
            f"</w:num>"
        )
        self._numbering.append(parse_xml(num_xml))
        return num_id


def attach_list_numbering(paragraph, num_id: int) -> None:
    """Bind a paragraph to a Word list numId with uniform 0.70 cm hanging indent."""
    ppr = paragraph._p.get_or_add_pPr()
    numpr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    nid = OxmlElement("w:numId")
    nid.set(qn("w:val"), str(num_id))
    numpr.append(ilvl)
    numpr.append(nid)
    ppr.append(numpr)
    paragraph.paragraph_format.left_indent = Cm(0.70)
    paragraph.paragraph_format.first_line_indent = Cm(-0.70)


# ---------------------------------------------------------------------------
# LaTeX -> OMML Converter + Simple Inline Unicode/Sub/Sup Formatter
# ---------------------------------------------------------------------------


def make_omml_run(
    text: str,
    *,
    size_pt: float = 12,
    style: str | None = None,
    normal: bool = False,
    bold: bool = False,
) -> OxmlElement:
    """Build an <m:r> element obeying strict child order (m:rPr, w:rPr, m:t)."""
    r = make_m("r")
    if normal:
        mrpr = make_m("rPr")
        mrpr.append(make_m("nor"))
        r.append(mrpr)
    elif style is not None:
        mrpr = make_m("rPr")
        sty = make_m("sty", val=style)
        mrpr.append(sty)
        r.append(mrpr)

    sz_half = str(int(round(size_pt * 2)))
    wrpr = OxmlElement("w:rPr")
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), MATH_FONT)
    rfonts.set(qn("w:hAnsi"), MATH_FONT)
    rfonts.set(qn("w:cs"), MATH_FONT)
    wrpr.append(rfonts)
    if bold:
        wrpr.append(OxmlElement("w:b"))
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "000000")
    wrpr.append(color)
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), sz_half)
    szcs = OxmlElement("w:szCs")
    szcs.set(qn("w:val"), sz_half)
    wrpr.append(sz)
    wrpr.append(szcs)
    r.append(wrpr)

    t = make_m("t")
    if text.startswith(" ") or text.endswith(" ") or "  " in text:
        t.set(f"{{{XML_NS}}}space", "preserve")
    t.text = text
    r.append(t)
    return r


class LatexToOmmlParser:
    """Recursive-descent parser transforming LaTeX math into OMML XML nodes."""

    def __init__(self, expr: str, *, display: bool, size_pt: float = 12, bold: bool = False) -> None:
        self.s = expr.strip()
        self.n = len(self.s)
        self.pos = 0
        self.display = display
        self.size_pt = size_pt
        self.bold = bold

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.s[self.pos].isspace():
            self.pos += 1

    def parse_until(self, stop_tokens: tuple[str, ...] = ()) -> list[OxmlElement]:
        """Parse math atoms until EOF or one of ``stop_tokens``."""
        nodes: list[OxmlElement] = []
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            if any(self.s.startswith(tok, self.pos) for tok in stop_tokens):
                break
            node = self._parse_scripted_atom()
            if node is not None:
                nodes.append(node)
        return nodes

    def _parse_group_nodes(self) -> list[OxmlElement]:
        self._skip_ws()
        if self.pos < self.n and self.s[self.pos] == "{":
            self.pos += 1
            nodes = self.parse_until(("}",))
            if self.pos < self.n and self.s[self.pos] == "}":
                self.pos += 1
            return nodes
        atom = self._parse_atom()
        return [atom] if atom is not None else []

    def _parse_raw_brace_text(self) -> str:
        self._skip_ws()
        if self.pos >= self.n or self.s[self.pos] != "{":
            return ""
        self.pos += 1
        depth = 1
        start = self.pos
        while self.pos < self.n and depth > 0:
            ch = self.s[self.pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    res = self.s[start:self.pos]
                    self.pos += 1
                    return res
            self.pos += 1
        return self.s[start:]

    def _parse_scripted_atom(self) -> OxmlElement | None:
        base = self._parse_atom()
        if base is None:
            return None

        # Attach prime marks directly onto the base run before sub/sup binding.
        while self.pos < self.n and self.s[self.pos] == "'":
            self.pos += 1
            self._append_prime(base)

        sub_nodes: list[OxmlElement] | None = None
        sup_nodes: list[OxmlElement] | None = None
        while True:
            self._skip_ws()
            if self.pos < self.n and self.s[self.pos] == "_" and sub_nodes is None:
                self.pos += 1
                sub_nodes = self._parse_group_nodes()
            elif self.pos < self.n and self.s[self.pos] == "^" and sup_nodes is None:
                self.pos += 1
                sup_nodes = self._parse_group_nodes()
            else:
                break

        # Handle \sum n-ary operator specially so its summand sits inside <m:e>.
        if base.tag == f"{{{M_NS}}}__nary__":
            nary = make_m("nary")
            npr = make_m("naryPr")
            npr.append(make_m("chr", val="\u2211"))
            npr.append(make_m("limLoc", val="undOvr" if self.display else "subSup"))
            npr.append(make_m("grow", val="1"))
            npr.append(make_m("subHide", val="0" if sub_nodes else "1"))
            npr.append(make_m("supHide", val="0" if sup_nodes else "1"))
            nary.append(npr)

            m_sub = make_m("sub")
            for node in sub_nodes or []:
                m_sub.append(node)
            m_sup = make_m("sup")
            for node in sup_nodes or []:
                m_sup.append(node)
            m_e = make_m("e")
            for node in self._parse_nary_body():
                m_e.append(node)

            nary.extend([m_sub, m_sup, m_e])
            return nary

        if sub_nodes is None and sup_nodes is None:
            return base
        if sub_nodes is not None and sup_nodes is not None:
            el = make_m("sSubSup")
            m_e = make_m("e")
            m_e.append(base)
            m_sub = make_m("sub")
            m_sub.extend(sub_nodes)
            m_sup = make_m("sup")
            m_sup.extend(sup_nodes)
            el.extend([m_e, m_sub, m_sup])
            return el
        if sub_nodes is not None:
            el = make_m("sSub")
            m_e = make_m("e")
            m_e.append(base)
            m_sub = make_m("sub")
            m_sub.extend(sub_nodes)
            el.extend([m_e, m_sub])
            return el

        el = make_m("sSup")
        m_e = make_m("e")
        m_e.append(base)
        m_sup = make_m("sup")
        m_sup.extend(sup_nodes)
        el.extend([m_e, m_sup])
        return el

    def _append_prime(self, node: OxmlElement) -> None:
        if node.tag == f"{{{M_NS}}}r":
            t = node.find(f"{{{M_NS}}}t")
            if t is not None and t.text is not None:
                t.text += "\u2032"
                return
        # Fallback if base wasn't a simple run.
        t = make_m("t")
        t.text = "\u2032"
        node.append(t)

    def _peek_command(self) -> str | None:
        """Return the LaTeX command name at ``self.pos`` respecting command boundaries."""
        if self.pos >= self.n or self.s[self.pos] != "\\":
            return None
        j = self.pos + 1
        if j < self.n and not self.s[j].isalpha():
            return self.s[j]
        while j < self.n and self.s[j].isalpha():
            j += 1
        return self.s[self.pos + 1 : j]

    def _parse_nary_body(self) -> list[OxmlElement]:
        """Collect multiplicative factors after ``\\sum`` until a relation/separator."""
        body: list[OxmlElement] = []
        stop_chars = {"+", "-", "=", ",", ";", "<", ">", ")", "]"}
        stop_cmds = {
            "right", "ge", "geq", "le", "leq", "leftarrow", "rightarrow",
            "approx", "in", "neq", "quad", "qquad", "end",
        }
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            ch = self.s[self.pos]
            if ch in stop_chars or ch == "}":
                break
            cmd = self._peek_command()
            if cmd in stop_cmds:
                break
            # Leading binary unary minus or relation inside summand wouldn't apply cleanly,
            # so single product chain keeps + b_j^{(l)} cleanly outside \sum.
            prev_pos = self.pos
            atom = self._parse_scripted_atom()
            if atom is None:
                if self.pos == prev_pos:
                    break
                continue
            body.append(atom)
        return body

    def _parse_atom(self) -> OxmlElement | None:
        self._skip_ws()
        if self.pos >= self.n:
            return None
        ch = self.s[self.pos]

        if ch == "{":
            nodes = self._parse_group_nodes()
            return self._wrap_nodes(nodes)

        if ch == "\\":
            return self._parse_command()

        # Numbers & operators stay upright ("p"); single Latin letters use default math italic.
        self.pos += 1
        if ch == "-":
            ch = "\u2212"  # true minus sign
        style = "p" if (ch.isdigit() or ch in "+=<>()[].,:;|\u2212") else None
        return make_omml_run(ch, size_pt=self.size_pt, style=style, bold=self.bold)

    def _wrap_nodes(self, nodes: list[OxmlElement]) -> OxmlElement:
        if len(nodes) == 1:
            return nodes[0]
        box = make_m("box")
        m_e = make_m("e")
        m_e.extend(nodes)
        box.append(m_e)
        return box

    def _parse_command(self) -> OxmlElement | None:
        self.pos += 1  # consume '\'
        if self.pos >= self.n:
            return None
        if not self.s[self.pos].isalpha():
            sym = self.s[self.pos]
            self.pos += 1
            if sym == "!":
                return None
            if sym == "{":
                inner = self.parse_until(("\\}",))
                if self.s.startswith("\\}", self.pos):
                    self.pos += 2
                d = make_m("d")
                dpr = make_m("dPr")
                dpr.append(make_m("begChr", val="{"))
                dpr.append(make_m("endChr", val="}"))
                m_e = make_m("e")
                m_e.extend(inner)
                d.extend([dpr, m_e])
                return d
            mapped = GREEK_AND_SYMBOLS.get(sym, sym)
            return make_omml_run(mapped, size_pt=self.size_pt, style="p", bold=self.bold)

        start = self.pos
        while self.pos < self.n and self.s[self.pos].isalpha():
            self.pos += 1
        cmd = self.s[start:self.pos]

        if cmd == "frac":
            num = self._parse_group_nodes()
            den = self._parse_group_nodes()
            f = make_m("f")
            fpr = make_m("fPr")
            fpr.append(make_m("type", val="bar"))
            m_num = make_m("num")
            m_num.extend(num)
            m_den = make_m("den")
            m_den.extend(den)
            f.extend([fpr, m_num, m_den])
            return f

        if cmd == "sum":
            return make_m("__nary__")

        if cmd == "left":
            self._skip_ws()
            beg_chr = self.s[self.pos]
            self.pos += 1
            inner = self.parse_until(("\\right",))
            if self.s.startswith("\\right", self.pos):
                self.pos += len("\\right")
                self._skip_ws()
                end_chr = self.s[self.pos]
                self.pos += 1
            else:
                end_chr = beg_chr
            d = make_m("d")
            dpr = make_m("dPr")
            dpr.append(make_m("begChr", val=beg_chr))
            dpr.append(make_m("endChr", val=end_chr))
            m_e = make_m("e")
            m_e.extend(inner)
            d.extend([dpr, m_e])
            return d

        if cmd == "begin":
            env = self._parse_raw_brace_text()
            if env == "cases":
                return self._parse_cases_env()
            raise ValueError(f"Unsupported LaTeX environment: {env}")

        if cmd == "text":
            txt = self._parse_raw_brace_text().replace("-", "\u2011")
            return make_omml_run(txt, size_pt=self.size_pt, normal=True, bold=self.bold)

        if cmd == "mathbf":
            txt = self._parse_raw_brace_text()
            return make_omml_run(txt, size_pt=self.size_pt, style="b", bold=True)

        if cmd == "mathbb":
            txt = self._parse_raw_brace_text()
            bb = {"R": "\u211D", "N": "\u2115", "Z": "\u2124"}.get(txt, txt)
            return make_omml_run(bb, size_pt=self.size_pt, style="p", bold=self.bold)

        if cmd == "mathcal":
            txt = self._parse_raw_brace_text()
            cal = {"L": "\u2112"}.get(txt, txt)
            return make_omml_run(cal, size_pt=self.size_pt, style="p", bold=self.bold)

        if cmd == "hat":
            inner = self._parse_group_nodes()
            acc = make_m("acc")
            accpr = make_m("accPr")
            accpr.append(make_m("chr", val="\u0302"))
            m_e = make_m("e")
            m_e.extend(inner)
            acc.extend([accpr, m_e])
            return acc

        if cmd in UPRIGHT_FUNCS:
            return make_omml_run(cmd, size_pt=self.size_pt, style="p", bold=self.bold)

        if cmd in GREEK_AND_SYMBOLS:
            glyph = GREEK_AND_SYMBOLS[cmd]
            # Lowercase Greek variables look naturally italicized in math; operators/spaces upright.
            upright = cmd in {
                "ge", "geq", "le", "leq", "times", "cdot", "leftarrow",
                "rightarrow", "approx", "in", "mid", "partial", "dots",
                "ldots", "infty", "pm", "neq", "quad", "qquad",
            }
            return make_omml_run(
                glyph,
                size_pt=self.size_pt,
                style="p" if upright else None,
                bold=self.bold,
            )

        raise ValueError(f"Unsupported LaTeX command: \\{cmd}")

    def _parse_cases_env(self) -> OxmlElement:
        """Build native Word curly brace wrapping a 2-column left-aligned matrix."""
        rows_nodes: list[list[list[OxmlElement]]] = []
        current_row: list[list[OxmlElement]] = []
        while self.pos < self.n:
            cell_nodes = self.parse_until(("&", "\\\\", "\\end"))
            current_row.append(cell_nodes)
            if self.s.startswith("&", self.pos):
                self.pos += 1
            elif self.s.startswith("\\\\", self.pos):
                self.pos += 2
                rows_nodes.append(current_row)
                current_row = []
            elif self.s.startswith("\\end", self.pos):
                self.pos += len("\\end")
                _ = self._parse_raw_brace_text()  # {cases}
                rows_nodes.append(current_row)
                break
            else:
                break

        cols = max((len(r) for r in rows_nodes), default=2)
        d = make_m("d")
        dpr = make_m("dPr")
        dpr.append(make_m("begChr", val="{"))
        dpr.append(make_m("endChr", val=""))
        m_e_outer = make_m("e")

        m = make_m("m")
        mpr = make_m("mPr")
        mcs = make_m("mcs")
        mc = make_m("mc")
        mcpr = make_m("mcPr")
        mcpr.append(make_m("count", val=str(cols)))
        mcpr.append(make_m("mcJc", val="left"))
        mc.append(mcpr)
        mcs.append(mc)
        mpr.append(mcs)
        m.append(mpr)

        for r_cells in rows_nodes:
            mr = make_m("mr")
            for c_idx in range(cols):
                me = make_m("e")
                if c_idx < len(r_cells):
                    me.extend(r_cells[c_idx])
                mr.append(me)
            m.append(mr)

        m_e_outer.append(m)
        d.extend([dpr, m_e_outer])
        return d


def build_omml_element(expr: str, *, display: bool, size_pt: float = 12, bold: bool = False) -> OxmlElement:
    """Compile LaTeX math ``expr`` into ``<m:oMathPara>`` (display) or ``<m:oMath>`` (inline)."""
    parser = LatexToOmmlParser(expr, display=display, size_pt=size_pt, bold=bold)
    nodes = parser.parse_until()
    omath = make_m("oMath")
    for node in nodes:
        omath.append(node)
    if not display:
        return omath
    omath_para = make_m("oMathPara")
    opr = make_m("oMathParaPr")
    opr.append(make_m("jc", val="center"))
    omath_para.append(opr)
    omath_para.append(omath)
    return omath_para


def should_use_omml_inline(expr: str) -> bool:
    """Decide whether an inline math expression requires Word native <m:oMath>."""
    # Expressions with fractions, hats, blackboard/calligraphic/bold vectors,
    # set-member/mid notation, or combined sub+superscripts need true OMML layout.
    return bool(
        re.search(r"\\frac|\\hat|\\mathcal|\\mathbb|\\mathbf|\\cdot|\\in|\\mid|\\\{", expr)
        or ("_" in expr and "^" in expr)
        or (len(expr) > 1 and "_" in expr and "(" in expr)
        or (len(expr) > 1 and "^" in expr and "(" in expr)
    )


def append_inline_unicode_math(
    paragraph,
    expr: str,
    *,
    size_pt: float,
    bold: bool,
    italic: bool,
) -> None:
    """Render simple inline math (comparisons, units, stats, single-script powers)
    into pure black Times New Roman Unicode runs with official Word sub/superscript.
    """
    # Exact/pattern cleanups before character streaming
    s = expr.replace(r"\!", "")
    for cmd, glyph in (
        (r"\times", "\u00D7"),
        (r"\cdot", "\u00B7"),
        (r"\rightarrow", "\u2192"),
        (r"\leftarrow", "\u2190"),
        (r"\approx", "\u2248"),
        (r"\ge", "\u2265"),
        (r"\le", "\u2264"),
        (r"\alpha", "\u03B1"),
        (r"\beta", "\u03B2"),
        (r"\eta", "\u03B7"),
        (r"\theta", "\u03B8"),
        (r"\mu", "\u03BC"),
        (r"\sigma", "\u03C3"),
        (r"\delta", "\u03B4"),
        (r"\dots", "\u2026"),
        (r"\qquad", "    "),
        (r"\quad", "  "),
        (r"\%", "%"),
        (r"\_", "_"),
    ):
        s = s.replace(cmd, glyph)

    # Parse segments sequentially: \text{...}, ^{...}, _{...}, single letters, numbers/symbols
    i = 0
    n = len(s)
    while i < n:
        if s.startswith(r"\text{", i):
            end = s.find("}", i + 6)
            txt = s[i + 6 : end]
            run = paragraph.add_run(txt)
            set_run_font(run, size_pt=size_pt, bold=bold, italic=italic)
            i = end + 1
            continue

        if s[i] in ("^", "_"):
            is_sup = s[i] == "^"
            i += 1
            if i < n and s[i] == "{":
                depth = 1
                j = i + 1
                while j < n and depth > 0:
                    if s[j] == "{":
                        depth += 1
                    elif s[j] == "}":
                        depth -= 1
                    j += 1
                script_txt = s[i + 1 : j - 1]
                i = j
            else:
                script_txt = s[i]
                i += 1
            has_text_cmd = r"\text{" in script_txt
            script_txt = re.sub(r"\\text\{([^}]*)\}", r"\1", script_txt)
            script_txt = script_txt.replace("-", "\u2212")
            run = paragraph.add_run(script_txt)
            set_run_font(
                run,
                size_pt=size_pt,
                bold=bold,
                italic=(script_txt.isalpha() and not is_sup and not has_text_cmd),
                superscript=is_sup,
                subscript=not is_sup,
            )
            continue

        ch = s[i]
        if ch.isalpha() and ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
            # Keep uppercase statistical/model abbreviations like FN, FP, TN, TP upright or italicized?
            # Traditional math italics apply to variables (p, r, d, N, z, y, l, L), while multi-letter
            # abbreviations like TP/TN/FP/FN also appear in statistical text; italicize variables smoothly.
            run = paragraph.add_run(ch)
            set_run_font(run, size_pt=size_pt, bold=bold, italic=True)
            i += 1
            continue

        # Collect digits, spaces, punctuation, Greek/Unicode operators
        j = i + 1
        while j < n and s[j] not in "^_\\abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ":
            j += 1
        chunk = s[i:j].replace("-", "\u2212") if any(op in s[i:j] for op in ("=", "<", ">")) else s[i:j]
        run = paragraph.add_run(chunk)
        set_run_font(run, size_pt=size_pt, bold=bold, italic=italic)
        i = j


# ---------------------------------------------------------------------------
# Inline Markdown Tokenizer (Handles Bold, Italic, Backticks, Inline Math)
# ---------------------------------------------------------------------------


@dataclass
class InlineToken:
    kind: str  # "text" | "code" | "math"
    value: str
    bold: bool = False
    italic: bool = False


def find_closing_double_star(text: str, start: int) -> int:
    """Locate closing ``**`` matching an opening ``**``, respecting nested ``*...*``."""
    i = start
    n = len(text)
    in_italic = False
    while i < n:
        ch = text[i]
        if ch == "$":
            nxt = text.find("$", i + 1)
            if nxt != -1:
                i = nxt + 1
                continue
        elif ch == "`":
            nxt = text.find("`", i + 1)
            if nxt != -1:
                i = nxt + 1
                continue
        elif text.startswith("***", i) and in_italic:
            # Close inner italic first, leaving the trailing '**' to close bold.
            return i + 1
        elif text.startswith("**", i) and not in_italic:
            return i
        elif ch == "*":
            if not in_italic and i + 1 < n and not text[i + 1].isspace():
                in_italic = True
            elif in_italic and i > start and not text[i - 1].isspace():
                in_italic = False
        i += 1
    raise ValueError(f"Unclosed '**' in inline text: {text[max(0, start - 10):start + 60]!r}")


def find_closing_single_star(text: str, start: int) -> int:
    """Locate closing ``*`` matching an opening ``*``."""
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "$":
            nxt = text.find("$", i + 1)
            if nxt != -1:
                i = nxt + 1
                continue
        elif ch == "`":
            nxt = text.find("`", i + 1)
            if nxt != -1:
                i = nxt + 1
                continue
        elif ch == "*" and i > start and not text[i - 1].isspace():
            return i
        i += 1
    raise ValueError(f"Unclosed '*' in inline text: {text[max(0, start - 10):start + 60]!r}")


def tokenize_inline(text: str, *, bold: bool = False, italic: bool = False) -> list[InlineToken]:
    """Recursively tokenize inline Markdown while preserving style state."""
    tokens: list[InlineToken] = []
    buf: list[str] = []
    i = 0
    n = len(text)

    def flush_buf() -> None:
        if buf:
            tokens.append(InlineToken("text", "".join(buf), bold=bold, italic=italic))
            buf.clear()

    while i < n:
        ch = text[i]
        if ch == "$":
            end = text.find("$", i + 1)
            if end == -1:
                raise ValueError(f"Unclosed inline math '$' in: {text!r}")
            flush_buf()
            tokens.append(InlineToken("math", text[i + 1 : end], bold=bold, italic=italic))
            i = end + 1
        elif ch == "`":
            end = text.find("`", i + 1)
            if end == -1:
                raise ValueError(f"Unclosed inline code '`' in: {text!r}")
            flush_buf()
            tokens.append(InlineToken("code", text[i + 1 : end], bold=bold, italic=italic))
            i = end + 1
        elif text.startswith("**", i):
            end = find_closing_double_star(text, i + 2)
            flush_buf()
            tokens.extend(tokenize_inline(text[i + 2 : end], bold=True, italic=italic))
            i = end + 2
        elif ch == "*" and i + 1 < n and not text[i + 1].isspace():
            end = find_closing_single_star(text, i + 1)
            flush_buf()
            tokens.extend(tokenize_inline(text[i + 1 : end], bold=bold, italic=True))
            i = end + 1
        else:
            buf.append(ch)
            i += 1

    flush_buf()
    return tokens


def populate_paragraph_from_markdown(
    paragraph,
    text: str,
    *,
    size_pt: float = 12,
    base_bold: bool = False,
    base_italic: bool = False,
    code_italic: bool = True,
) -> None:
    """Append formatted Word runs and OMML math elements from Markdown inline text."""
    for tok in tokenize_inline(text, bold=base_bold, italic=base_italic):
        if tok.kind == "text":
            run = paragraph.add_run(tok.value)
            set_run_font(run, size_pt=size_pt, bold=tok.bold, italic=tok.italic)
        elif tok.kind == "code":
            # Strip backticks cleanly; render binary flags ('0', '1') upright and English identifiers italic.
            is_it = False if tok.value in UPRIGHT_CODE_TOKENS else (code_italic or tok.italic)
            run = paragraph.add_run(tok.value)
            set_run_font(run, size_pt=size_pt, bold=tok.bold, italic=is_it)
        elif tok.kind == "math":
            if should_use_omml_inline(tok.value):
                omml = build_omml_element(tok.value, display=False, size_pt=size_pt, bold=tok.bold)
                paragraph._p.append(omml)
            else:
                append_inline_unicode_math(
                    paragraph,
                    tok.value,
                    size_pt=size_pt,
                    bold=tok.bold,
                    italic=tok.italic,
                )


# ---------------------------------------------------------------------------
# Cover Page, TOC Placeholder, and Table Formatting
# ---------------------------------------------------------------------------


def set_cell_margins(cell, *, top_pt: float = 4, bottom_pt: float = 4, left_pt: float = 5, right_pt: float = 5) -> None:
    """Set per-cell padding in twips (1 pt = 20 twips)."""
    tcpr = cell._tc.get_or_add_tcPr()
    tc_mar = tcpr.find(qn("w:tcMar"))
    if tc_mar is not None:
        tcpr.remove(tc_mar)
    tc_mar = OxmlElement("w:tcMar")
    for side, pts in (("top", top_pt), ("bottom", bottom_pt), ("left", left_pt), ("right", right_pt)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(int(round(pts * 20))))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tcpr.append(tc_mar)


def set_cell_shading(cell, fill_hex: str) -> None:
    tcpr = cell._tc.get_or_add_tcPr()
    shd = tcpr.find(qn("w:shd"))
    if shd is not None:
        tcpr.remove(shd)
    tcpr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>'))


def set_table_borders_monochrome(table) -> None:
    """Apply clean 0.5 pt (sz=4) pure black borders to every edge of the table."""
    tblpr = table._tbl.tblPr
    old_borders = tblpr.find(qn("w:tblBorders"))
    if old_borders is not None:
        tblpr.remove(old_borders)
    borders_xml = (
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        '  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        "</w:tblBorders>"
    )
    tblpr.append(parse_xml(borders_xml))


def clear_table_borders(table) -> None:
    """Remove all visible borders from layout tables on the Cover Page."""
    tblpr = table._tbl.tblPr
    old_borders = tblpr.find(qn("w:tblBorders"))
    if old_borders is not None:
        tblpr.remove(old_borders)
    borders_xml = (
        f'<w:tblBorders {nsdecls("w")}>'
        '  <w:top w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:bottom w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        '  <w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        "</w:tblBorders>"
    )
    tblpr.append(parse_xml(borders_xml))


def set_fixed_table_widths(table, widths_cm: Iterable[float]) -> None:
    """Enforce exact column widths summing to 14.0 cm via tblGrid + tblLayout."""
    widths_list = list(widths_cm)
    table.autofit = False
    tblpr = table._tbl.tblPr
    tbl_w = tblpr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tblpr.append(tbl_w)
    total_dxa = int(round(sum(widths_list) * 567))
    tbl_w.set(qn("w:w"), str(total_dxa))
    tbl_w.set(qn("w:type"), "dxa")

    layout = tblpr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tblpr.append(layout)
    layout.set(qn("w:type"), "fixed")

    # Replace tblGrid to match exact twip widths.
    old_grid = table._tbl.find(qn("w:tblGrid"))
    if old_grid is not None:
        table._tbl.remove(old_grid)
    new_grid = OxmlElement("w:tblGrid")
    for w_cm in widths_list:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w_cm * 567))))
        new_grid.append(gc)
    tblpr.addnext(new_grid)

    for row in table.rows:
        for idx, w_cm in enumerate(widths_list):
            cell = row.cells[idx]
            tcpr = cell._tc.get_or_add_tcPr()
            tcw = tcpr.find(qn("w:tcW"))
            if tcw is None:
                tcw = OxmlElement("w:tcW")
                tcpr.insert(0, tcw)
            tcw.set(qn("w:w"), str(int(round(w_cm * 567))))
            tcw.set(qn("w:type"), "dxa")


def add_cover_page(doc: Document) -> None:
    """Create the monochrome Cover Page (Halaman Sampul) before TOC & BAB I."""
    p_type = doc.add_paragraph()
    p_type.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_type.paragraph_format.space_before = Pt(0)
    p_type.paragraph_format.space_after = Pt(28)
    p_type.paragraph_format.line_spacing = 1.5
    p_type.paragraph_format.first_line_indent = Cm(0)
    r1 = p_type.add_run("LAPORAN PROJECT 3\nMATA KULIAH DATA SCIENCE")
    set_run_font(r1, size_pt=14, bold=True)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(42)
    p_title.paragraph_format.line_spacing = 1.5
    p_title.paragraph_format.first_line_indent = Cm(0)
    title_runs = [
        ("KLASIFIKASI RISIKO PENYAKIT DIABETES MELITUS MENGGUNAKAN METODE ", False),
        ("BACKPROPAGATION NEURAL NETWORK", True),
        (" (BPNN) PADA DATASET ", False),
        ("PIMA INDIANS DIABETES", True),
    ]
    for txt, is_it in title_runs:
        r = p_title.add_run(txt)
        set_run_font(r, size_pt=14, bold=True, italic=is_it)

    # Clean, easily removable thin monochrome logo placeholder box.
    p_logo = doc.add_paragraph()
    p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_logo.paragraph_format.left_indent = Cm(4.75)
    p_logo.paragraph_format.right_indent = Cm(4.75)
    p_logo.paragraph_format.first_line_indent = Cm(0)
    p_logo.paragraph_format.space_before = Pt(12)
    p_logo.paragraph_format.space_after = Pt(42)
    p_logo.paragraph_format.line_spacing = 1.5
    ppr = p_logo._p.get_or_add_pPr()
    ppr.append(
        parse_xml(
            f'<w:pBdr {nsdecls("w")}>'
            '  <w:top w:val="single" w:sz="4" w:space="18" w:color="000000"/>'
            '  <w:left w:val="single" w:sz="4" w:space="12" w:color="000000"/>'
            '  <w:bottom w:val="single" w:sz="4" w:space="18" w:color="000000"/>'
            '  <w:right w:val="single" w:sz="4" w:space="12" w:color="000000"/>'
            "</w:pBdr>"
        )
    )
    rl = p_logo.add_run("[Logo Universitas]")
    set_run_font(rl, size_pt=11, italic=True)

    p_by = doc.add_paragraph()
    p_by.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_by.paragraph_format.space_before = Pt(12)
    p_by.paragraph_format.space_after = Pt(10)
    p_by.paragraph_format.line_spacing = 1.15
    p_by.paragraph_format.first_line_indent = Cm(0)
    r_by = p_by.add_run("Disusun Oleh:")
    set_run_font(r_by, size_pt=12, bold=True)

    # Borderless centered author table so numbers, names, and NIMs align neatly.
    tbl = doc.add_table(rows=3, cols=3)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    clear_table_borders(tbl)
    members = [
        ("1.", "Nisrina Retnosari", "2401020060"),
        ("2.", "Dhiya Zarifa", "2401020075"),
        ("3.", "Adib Haryadi", "2401020076"),
    ]
    col_widths = [0.8, 5.2, 3.0]
    set_fixed_table_widths(tbl, col_widths)
    for row_idx, (num_str, name_str, nim_str) in enumerate(members):
        row = tbl.rows[row_idx]
        for col_idx, val in enumerate((num_str, name_str, nim_str)):
            cell = row.cells[col_idx]
            set_cell_margins(cell, top_pt=2, bottom_pt=2, left_pt=4, right_pt=4)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            cp = cell.paragraphs[0]
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.line_spacing = 1.15
            cp.paragraph_format.first_line_indent = Cm(0)
            cp.alignment = (
                WD_ALIGN_PARAGRAPH.RIGHT if col_idx == 2 else WD_ALIGN_PARAGRAPH.LEFT
            )
            cr = cp.add_run(val)
            set_run_font(cr, size_pt=12, bold=False)

    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.space_before = Pt(72)
    p_inst.paragraph_format.space_after = Pt(0)
    p_inst.paragraph_format.line_spacing = 1.5
    p_inst.paragraph_format.first_line_indent = Cm(0)
    ri = p_inst.add_run(
        "PROGRAM STUDI TEKNIK INFORMATIKA\n"
        "FAKULTAS TEKNIK\n"
        "[NAMA UNIVERSITAS]\n"
        "2026"
    )
    set_run_font(ri, size_pt=12, bold=True)


def add_toc_placeholder_page(doc: Document) -> None:
    """Insert an optional blank Table of Contents page between Cover and BAB I."""
    p_title = doc.add_paragraph()
    p_title.paragraph_format.page_break_before = True
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(18)
    p_title.paragraph_format.line_spacing = 1.15
    p_title.paragraph_format.first_line_indent = Cm(0)
    rt = p_title.add_run("DAFTAR ISI")
    set_run_font(rt, size_pt=14, bold=True)

    p_note = doc.add_paragraph()
    p_note.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_note.paragraph_format.space_before = Pt(24)
    p_note.paragraph_format.space_after = Pt(0)
    p_note.paragraph_format.first_line_indent = Cm(0)
    rn = p_note.add_run("[Halaman Daftar Isi \u2014 Generate Otomatis di Word setelah BAB III\u2013V selesai]")
    set_run_font(rn, size_pt=11, italic=True)


def render_table(doc: Document, headers: list[str], alignments: list[str], rows: list[list[str]], table_key: str) -> None:
    """Build a monochrome academic table with 0.5 pt borders, #EAEAEA header, and XML repeat/split guards."""
    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders_monochrome(tbl)
    widths = TABLE_WIDTHS_CM[table_key]
    set_fixed_table_widths(tbl, widths)

    # Header row
    hdr_row = tbl.rows[0]
    trpr = hdr_row._tr.get_or_add_trPr()
    trpr.append(OxmlElement("w:tblHeader"))
    trpr.append(OxmlElement("w:cantSplit"))

    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        set_cell_shading(cell, "EAEAEA")
        set_cell_margins(cell, top_pt=4, bottom_pt=4, left_pt=5, right_pt=5)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cp = cell.paragraphs[0]
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.line_spacing = 1.0
        cp.paragraph_format.space_before = Pt(0)
        cp.paragraph_format.space_after = Pt(0)
        cp.paragraph_format.first_line_indent = Cm(0)
        populate_paragraph_from_markdown(
            cp, h_text, size_pt=10, base_bold=True, base_italic=False, code_italic=False
        )

    # Data rows
    for r_idx, row_vals in enumerate(rows, start=1):
        row = tbl.rows[r_idx]
        r_trpr = row._tr.get_or_add_trPr()
        r_trpr.append(OxmlElement("w:cantSplit"))

        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            set_cell_margins(cell, top_pt=4, bottom_pt=4, left_pt=5, right_pt=5)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            cp = cell.paragraphs[0]
            cp.paragraph_format.line_spacing = 1.0
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.first_line_indent = Cm(0)
            cp.alignment = (
                WD_ALIGN_PARAGRAPH.CENTER if alignments[c_idx] == "center" else WD_ALIGN_PARAGRAPH.LEFT
            )
            # Keep feature names in Table 2.1 column 2 clean upright regular without backticks.
            code_it = not (table_key == "2.1" and c_idx == 1)
            populate_paragraph_from_markdown(
                cp, val, size_pt=10, base_bold=False, base_italic=False, code_italic=code_it
            )


# ---------------------------------------------------------------------------
# Markdown Block Parser & Document Assembly
# ---------------------------------------------------------------------------


def parse_md_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [col.strip() for col in stripped.split("|")]


def parse_alignments(sep_line: str) -> list[str]:
    cols = parse_md_table_row(sep_line)
    aligns: list[str] = []
    for col in cols:
        if col.startswith(":") and col.endswith(":"):
            aligns.append("center")
        elif col.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    return aligns


def is_continuation_paragraph(raw_line: str) -> bool:
    """Return True if a prose paragraph immediately continues an equation/list sentence."""
    cleaned = re.sub(r"^[*`$\s]+", "", raw_line)
    if not cleaned:
        return False
    return cleaned[0].islower()


def convert_markdown_to_docx(md_path: Path, docx_path: Path) -> None:
    """Parse ``md_path`` strictly preserving content and generate ``docx_path``."""
    lines = md_path.read_text(encoding="utf-8").splitlines()

    doc = Document()
    configure_styles_and_page(doc)
    num_mgr = ListNumberingManager(doc)

    add_cover_page(doc)
    add_toc_placeholder_page(doc)

    # Locate the end of the informal Markdown header block before BAB I ('---').
    i = 0
    while i < len(lines) and lines[i].strip() != "---":
        i += 1
    if i < len(lines) and lines[i].strip() == "---":
        i += 1

    in_bibliography = False
    prev_block_kind = ""

    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue

        # Chapter Heading 1 (merge consecutive '## BAB X' + '## TITLE' for clean single-entry TOC)
        if line.startswith("## ") and not line.startswith("### "):
            title_parts = [line[3:].strip()]
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if j < len(lines) and lines[j].strip().startswith("## ") and not lines[j].strip().startswith("### "):
                title_parts.append(lines[j].strip()[3:].strip())
                i = j + 1
            else:
                i += 1

            p = doc.add_paragraph(style="Heading 1")
            for idx, part in enumerate(title_parts):
                if idx > 0:
                    br_run = p.add_run()
                    set_run_font(br_run, size_pt=14, bold=True)
                    br_run.add_break()
                r = p.add_run(part.upper())
                set_run_font(r, size_pt=14, bold=True)

            in_bibliography = "DAFTAR PUSTAKA" in title_parts[-1].upper()
            prev_block_kind = "heading"
            continue

        # Subsection Heading 2 (1.1 .. 2.7)
        if line.startswith("### "):
            sub_text = line[4:].strip()
            p = doc.add_paragraph(style="Heading 2")
            populate_paragraph_from_markdown(
                p, sub_text, size_pt=12, base_bold=True, base_italic=False
            )
            i += 1
            prev_block_kind = "heading"
            continue

        # Block display equation $$...$$
        if line.startswith("$$") and line.endswith("$$") and len(line) > 4:
            expr = line[2:-2].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.first_line_indent = Cm(0)
            p._p.append(build_omml_element(expr, display=True, size_pt=12))
            i += 1
            prev_block_kind = "equation"
            continue

        # Table caption (**Tabel 2.1 ...** or **Tabel 2.2 ...**)
        if line.startswith("**Tabel ") and line.endswith("**"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.keep_with_next = True
            populate_paragraph_from_markdown(
                p, line, size_pt=11, base_bold=False, base_italic=False
            )
            i += 1
            prev_block_kind = "caption"
            continue

        # Markdown table
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            headers = parse_md_table_row(lines[i])
            alignments = parse_alignments(lines[i + 1])
            table_rows: list[list[str]] = []
            k = i + 2
            while k < len(lines) and lines[k].strip().startswith("|"):
                table_rows.append(parse_md_table_row(lines[k]))
                k += 1
            table_key = "2.1" if "Nama Fitur" in headers else "2.2"
            render_table(doc, headers, alignments, table_rows, table_key)
            i = k
            prev_block_kind = "table"
            continue

        # Numbered list group
        if re.match(r"^\d+\.\s+", line):
            num_id = num_mgr.new_num_id(ordered=True)
            k = i
            items: list[str] = []
            while k < len(lines):
                m = re.match(r"^\d+\.\s+(.*)$", lines[k].strip())
                if not m:
                    break
                items.append(m.group(1))
                k += 1
            for idx, item_txt in enumerate(items):
                p = doc.add_paragraph()
                attach_list_numbering(p, num_id)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(6 if idx == len(items) - 1 else 3)
                populate_paragraph_from_markdown(p, item_txt, size_pt=12)
            i = k
            prev_block_kind = "list"
            continue

        # Bulleted list group
        if line.startswith("- "):
            num_id = num_mgr.new_num_id(ordered=False)
            k = i
            items = []
            while k < len(lines) and lines[k].strip().startswith("- "):
                items.append(lines[k].strip()[2:].strip())
                k += 1
            for idx, item_txt in enumerate(items):
                p = doc.add_paragraph()
                attach_list_numbering(p, num_id)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(6 if idx == len(items) - 1 else 3)
                populate_paragraph_from_markdown(p, item_txt, size_pt=12)
            i = k
            prev_block_kind = "list"
            continue

        # Bibliography entry ([1] .. [12])
        if in_bibliography and re.match(r"^\[\d+\]\s+", line):
            bib_line = re.sub(r"^(\[\d+\])\s+", r"\1\t", line, count=1)
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.left_indent = Cm(1.0)
            p.paragraph_format.first_line_indent = Cm(-1.0)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
            populate_paragraph_from_markdown(p, bib_line, size_pt=12)
            i += 1
            prev_block_kind = "bib"
            continue

        # Standard body paragraph
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(6 if prev_block_kind == "table" else 0)
        p.paragraph_format.space_after = Pt(6)
        no_indent = prev_block_kind in ("equation", "list") and is_continuation_paragraph(line)
        p.paragraph_format.first_line_indent = Cm(0 if no_indent else 1.25)
        populate_paragraph_from_markdown(p, line, size_pt=12)
        i += 1
        prev_block_kind = "para"

    doc.save(str(docx_path))


if __name__ == "__main__":
    convert_markdown_to_docx(SOURCE_MD, OUTPUT_DOCX)
    print(f"Generated {OUTPUT_DOCX} successfully.")
