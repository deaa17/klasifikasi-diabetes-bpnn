"""Convert ``laporan_lengkap.md`` into the complete monochrome Word report.

Reuses the verified OMML equation parser and OOXML helpers from
``convert_to_docx.py`` while adding support for:
- Markdown image embedding (``![caption](rel_path)``) with proportional sizing
  within A4 margins and optional thin borders on light-mode UI screenshots.
- Complete typography (16 pt chapter titles, 14 pt subsections, 12 pt body,
  centered footer page numbers, cover page without page number).
- Uncolored monochrome tables (``tblHeader``, ``cantSplit``) across all 11
  tables (Tabel 2.1–4.7), using landscape A4 sections for wide multi-column
  tables (Tabel 4.4 and Tabel 4.6).
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt
from PIL import Image

import convert_to_docx as base

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_MD = SCRIPT_DIR / "laporan_lengkap.md"
OUTPUT_DOCX = SCRIPT_DIR / "Laporan_Project3_DataScience_Lengkap.docx"

# Column widths (cm) summing to 14.00 cm (portrait) or 22.70 cm (landscape)
TABLE_LAYOUTS: dict[str, dict] = {
    "2.1": {"widths": [0.80, 3.85, 2.65, 5.05, 1.65], "font_pt": 9.5, "pad_x": 4, "landscape": False},
    "2.2": {"widths": [0.80, 2.25, 3.35, 3.80, 3.80], "font_pt": 9.5, "pad_x": 4, "landscape": False},
    "3.1": {"widths": [1.00, 3.15, 2.55, 3.60, 3.70], "font_pt": 9.0, "pad_x": 4, "landscape": False},
    "3.2": {"widths": [3.50, 3.00, 3.20, 4.30], "font_pt": 9.0, "pad_x": 4, "landscape": False},
    "4.1": {"widths": [3.45, 2.15, 2.15, 2.15, 4.10], "font_pt": 9.5, "pad_x": 4, "landscape": False},
    "4.2": {"widths": [3.45, 1.15, 1.40, 1.35, 1.25, 1.35, 1.40, 1.35, 1.30], "font_pt": 8.5, "pad_x": 2.5, "landscape": False},
    "4.3": {"widths": [3.10, 3.60, 3.50, 3.80], "font_pt": 9.5, "pad_x": 4, "landscape": False},
    "4.4": {"widths": [3.65, 1.65, 1.65, 1.45, 2.25, 2.25, 4.10, 4.00, 1.70], "font_pt": 8.5, "pad_x": 3, "landscape": True},
    "4.5": {"widths": [3.45, 1.95, 1.95, 1.55, 1.80, 1.55, 1.75], "font_pt": 8.5, "pad_x": 3, "landscape": False},
    "4.6": {"widths": [4.30, 1.15, 1.40, 1.40, 1.30, 1.35, 1.35, 1.45, 1.55, 1.45, 0.80, 0.80, 0.80, 0.80, 2.80], "font_pt": 8.5, "pad_x": 2, "landscape": True},
    "4.7": {"widths": [2.35, 3.35, 3.75, 1.95, 2.60], "font_pt": 9.0, "pad_x": 3.5, "landscape": False},
}

BORDERED_SCREENSHOTS = {"ui_input.png", "ui_hasil.png"}


def configure_full_report_styles_and_page(doc: Document) -> None:
    """Configure A4 portrait margins, centered bottom page numbers, and 16/14/12 pt typography."""
    section = doc.sections[0]
    section.orientation = WD_ORIENT.PORTRAIT
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(4.0)
    section.top_margin = Cm(3.0)
    section.right_margin = Cm(3.0)
    section.bottom_margin = Cm(3.0)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)
    section.different_first_page_header_footer = True

    fp_footer = section.first_page_footer
    if fp_footer.paragraphs:
        fp_footer.paragraphs[0].text = ""

    footer = section.footer
    fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)
    base.add_page_number_field(fp, size_pt=11)

    styles = doc.styles

    normal = styles["Normal"]
    base.set_style_font(normal, base.BODY_FONT, 12, bold=False)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    h1 = styles["Heading 1"]
    base.set_style_font(h1, base.BODY_FONT, 16, bold=True)
    h1.paragraph_format.line_spacing = 1.15
    h1.paragraph_format.space_before = Pt(0)
    h1.paragraph_format.space_after = Pt(18)
    h1.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    h1.paragraph_format.first_line_indent = Cm(0)
    h1.paragraph_format.keep_with_next = True
    h1.paragraph_format.page_break_before = True

    h2 = styles["Heading 2"]
    base.set_style_font(h2, base.BODY_FONT, 14, bold=True)
    h2.paragraph_format.line_spacing = 1.3
    h2.paragraph_format.space_before = Pt(12)
    h2.paragraph_format.space_after = Pt(6)
    h2.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2.paragraph_format.first_line_indent = Cm(0)
    h2.paragraph_format.keep_with_next = True


def switch_section(doc: Document, *, landscape: bool) -> None:
    """Add a new page section preserving centered footer page numbering."""
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    sec.different_first_page_header_footer = False
    if landscape:
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width = Cm(29.7)
        sec.page_height = Cm(21.0)
    else:
        sec.orientation = WD_ORIENT.PORTRAIT
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
    sec.left_margin = Cm(4.0)
    sec.top_margin = Cm(3.0)
    sec.right_margin = Cm(3.0)
    sec.bottom_margin = Cm(3.0)
    sec.header_distance = Cm(1.5)
    sec.footer_distance = Cm(1.5)
    sec.header.is_linked_to_previous = True
    sec.footer.is_linked_to_previous = True


def add_picture_border(inline_shape, *, color_hex: str = "555555", width_pt: float = 0.75) -> None:
    """Add a clean thin solid border around an embedded DrawingML picture."""
    inline = inline_shape._inline
    pic = inline.graphic.graphicData.pic
    spPr = pic.spPr
    a_ns = "http://schemas.openxmlformats.org/drawingml/2006/main"
    existing_ln = spPr.find(f"{{{a_ns}}}ln")
    if existing_ln is not None:
        spPr.remove(existing_ln)
    w_emu = int(round(width_pt * 12700))
    ln_xml = (
        f'<a:ln {nsdecls("a")} w="{w_emu}">'
        f'  <a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill>'
        f'  <a:prstDash val="solid"/>'
        f"</a:ln>"
    )
    spPr.append(parse_xml(ln_xml))


def add_centered_image(doc: Document, img_path: Path) -> None:
    """Insert an image centered, sized proportionally within A4 margins without clipping."""
    if not img_path.exists():
        raise FileNotFoundError(f"Gambar tidak ditemukan: {img_path}")

    with Image.open(img_path) as im:
        px_w, px_h = im.size
    ratio = px_w / px_h

    # Usable A4 portrait width = 14.0 cm = 5.51 in; keep slightly under 5.50 in (within 5.8 in limit).
    max_w_in = 5.45
    max_h_in = 4.50
    width_in = max_w_in
    height_in = width_in / ratio
    if height_in > max_h_in:
        height_in = max_h_in
        width_in = height_in * ratio

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = True

    run = p.add_run()
    shape = run.add_picture(str(img_path), width=Inches(width_in))
    if img_path.name in BORDERED_SCREENSHOTS:
        add_picture_border(shape, color_hex="555555", width_pt=0.75)


def extract_table_key(caption_line: str) -> str:
    m = re.search(r"\*\*Tabel\s+(\d+\.\d+)", caption_line)
    if not m:
        raise ValueError(f"Tidak dapat mengenali nomor tabel dari: {caption_line!r}")
    return m.group(1)


def render_uncolored_table(
    doc: Document,
    headers: list[str],
    alignments: list[str],
    rows: list[list[str]],
    table_key: str,
) -> None:
    """Render an uncolored monochrome academic table with tblHeader, cantSplit, and fixed widths."""
    layout = TABLE_LAYOUTS[table_key]
    widths = layout["widths"]
    font_pt = layout["font_pt"]
    pad_x = layout["pad_x"]

    tbl = doc.add_table(rows=len(rows) + 1, cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    base.set_table_borders_monochrome(tbl)
    base.set_fixed_table_widths(tbl, widths)

    hdr_row = tbl.rows[0]
    trpr = hdr_row._tr.get_or_add_trPr()
    trpr.append(OxmlElement("w:tblHeader"))
    trpr.append(OxmlElement("w:cantSplit"))

    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        base.set_cell_margins(cell, top_pt=3.5, bottom_pt=3.5, left_pt=pad_x, right_pt=pad_x)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cp = cell.paragraphs[0]
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.line_spacing = 1.0
        cp.paragraph_format.space_before = Pt(0)
        cp.paragraph_format.space_after = Pt(0)
        cp.paragraph_format.first_line_indent = Cm(0)
        base.populate_paragraph_from_markdown(
            cp, h_text, size_pt=font_pt, base_bold=True, base_italic=False, code_italic=False
        )

    for r_idx, row_vals in enumerate(rows, start=1):
        row = tbl.rows[r_idx]
        r_trpr = row._tr.get_or_add_trPr()
        r_trpr.append(OxmlElement("w:cantSplit"))

        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            base.set_cell_margins(cell, top_pt=3.0, bottom_pt=3.0, left_pt=pad_x, right_pt=pad_x)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            cp = cell.paragraphs[0]
            cp.paragraph_format.line_spacing = 1.0
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.first_line_indent = Cm(0)
            cp.alignment = (
                WD_ALIGN_PARAGRAPH.CENTER if alignments[c_idx] == "center" else WD_ALIGN_PARAGRAPH.LEFT
            )
            code_it = not (table_key == "2.1" and c_idx == 1)
            base.populate_paragraph_from_markdown(
                cp, val, size_pt=font_pt, base_bold=False, base_italic=False, code_italic=code_it
            )


def convert_full_markdown_to_docx(md_path: Path, docx_path: Path) -> None:
    """Parse ``laporan_lengkap.md`` into ``Laporan_Project3_DataScience_Lengkap.docx``."""
    md_dir = md_path.resolve().parent
    lines = md_path.read_text(encoding="utf-8").splitlines()

    doc = Document()
    configure_full_report_styles_and_page(doc)
    num_mgr = base.ListNumberingManager(doc)

    base.add_cover_page(doc)
    base.add_toc_placeholder_page(doc)

    i = 0
    while i < len(lines) and lines[i].strip() != "---":
        i += 1
    if i < len(lines) and lines[i].strip() == "---":
        i += 1

    in_bibliography = False
    prev_block_kind = ""
    pending_table_caption: str | None = None

    while i < len(lines):
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue

        # Heading 1: BAB I..V + Title, or DAFTAR PUSTAKA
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
                    base.set_run_font(br_run, size_pt=16, bold=True)
                    br_run.add_break()
                r = p.add_run(part.upper())
                base.set_run_font(r, size_pt=16, bold=True)

            in_bibliography = "DAFTAR PUSTAKA" in title_parts[-1].upper()
            prev_block_kind = "heading"
            continue

        # Heading 2: 1.1 .. 5.2
        if line.startswith("### "):
            sub_text = line[4:].strip()
            p = doc.add_paragraph(style="Heading 2")
            base.populate_paragraph_from_markdown(
                p, sub_text, size_pt=14, base_bold=True, base_italic=False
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
            p._p.append(base.build_omml_element(expr, display=True, size_pt=12))
            i += 1
            prev_block_kind = "equation"
            continue

        # Markdown image ![alt](relative_path)
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
        if img_match:
            rel_path = img_match.group(2).strip()
            add_centered_image(doc, (md_dir / rel_path).resolve())
            i += 1
            prev_block_kind = "image"
            continue

        # Figure caption (**Gambar 4.x ...**)
        if line.startswith("**Gambar ") and line.endswith("**"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(10)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.first_line_indent = Cm(0)
            base.populate_paragraph_from_markdown(
                p, line, size_pt=10.5, base_bold=False, base_italic=False
            )
            i += 1
            prev_block_kind = "caption"
            continue

        # Table caption (**Tabel X.Y ...**)
        if line.startswith("**Tabel ") and line.endswith("**"):
            pending_table_caption = line
            i += 1
            continue

        # Markdown table
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            headers = base.parse_md_table_row(lines[i])
            alignments = base.parse_alignments(lines[i + 1])
            table_rows: list[list[str]] = []
            k = i + 2
            while k < len(lines) and lines[k].strip().startswith("|"):
                table_rows.append(base.parse_md_table_row(lines[k]))
                k += 1

            if pending_table_caption is None:
                raise ValueError(f"Tabel tanpa judul ditemukan di baris {i + 1}")
            table_key = extract_table_key(pending_table_caption)
            use_landscape = TABLE_LAYOUTS[table_key]["landscape"]

            if use_landscape:
                switch_section(doc, landscape=True)

            cap_p = doc.add_paragraph()
            cap_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            cap_p.paragraph_format.space_before = Pt(8)
            cap_p.paragraph_format.space_after = Pt(4)
            cap_p.paragraph_format.line_spacing = 1.15
            cap_p.paragraph_format.first_line_indent = Cm(0)
            cap_p.paragraph_format.keep_with_next = True
            base.populate_paragraph_from_markdown(
                cap_p, pending_table_caption, size_pt=11, base_bold=False, base_italic=False
            )
            pending_table_caption = None

            render_uncolored_table(doc, headers, alignments, table_rows, table_key)

            if use_landscape:
                switch_section(doc, landscape=False)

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
                base.attach_list_numbering(p, num_id)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(6 if idx == len(items) - 1 else 3)
                base.populate_paragraph_from_markdown(p, item_txt, size_pt=12)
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
                base.attach_list_numbering(p, num_id)
                p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
                p.paragraph_format.line_spacing = 1.5
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(6 if idx == len(items) - 1 else 3)
                base.populate_paragraph_from_markdown(p, item_txt, size_pt=12)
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
            base.populate_paragraph_from_markdown(p, bib_line, size_pt=12)
            i += 1
            prev_block_kind = "bib"
            continue

        # Standard body paragraph
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(6 if prev_block_kind == "table" else 0)
        p.paragraph_format.space_after = Pt(6)
        no_indent = prev_block_kind in ("equation", "list") and base.is_continuation_paragraph(line)
        p.paragraph_format.first_line_indent = Cm(0 if no_indent else 1.25)
        base.populate_paragraph_from_markdown(p, line, size_pt=12)
        i += 1
        prev_block_kind = "para"

    doc.save(str(docx_path))


if __name__ == "__main__":
    convert_full_markdown_to_docx(SOURCE_MD, OUTPUT_DOCX)
    print(f"Generated {OUTPUT_DOCX} successfully.")
