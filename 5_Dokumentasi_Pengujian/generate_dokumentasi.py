"""Buat Dokumentasi Hasil Pengujian Aplikasi (Black-Box Testing) format DOCX & PDF.

Menghasilkan:
- 5_Dokumentasi_Pengujian/Dokumentasi_Hasil_Pengujian_Aplikasi.docx
- 5_Dokumentasi_Pengujian/Dokumentasi_Hasil_Pengujian_Aplikasi.pdf (via Word COM)
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

SCRIPT_DIR = Path(__file__).resolve().parent
SHOTS_DIR = SCRIPT_DIR / "screenshots"
OUT_DOCX = SCRIPT_DIR / "Dokumentasi_Hasil_Pengujian_Aplikasi.docx"
OUT_PDF = SCRIPT_DIR / "Dokumentasi_Hasil_Pengujian_Aplikasi.pdf"

BLACK = RGBColor(0x00, 0x00, 0x00)
BODY_FONT = "Times New Roman"


def set_run_font(
    run, *, size_pt: float = 12, bold: bool = False, italic: bool = False
) -> None:
    """Apply pure black Times New Roman formatting with no Word theme overrides."""
    run.font.name = BODY_FONT
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = BLACK
    rpr = run._r.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)


def add_formatted_runs(
    paragraph, segments: list[tuple[str, bool, bool]], *, size_pt: float = 12
) -> None:
    """Append (text, bold, italic) tuples to a paragraph in Times New Roman."""
    for text, is_bold, is_italic in segments:
        r = paragraph.add_run(text)
        set_run_font(r, size_pt=size_pt, bold=is_bold, italic=is_italic)


def add_page_number_field(paragraph, *, size_pt: float = 11) -> None:
    """Insert a centered PAGE field in the footer."""
    for kind, txt in (("begin", None), ("instr", " PAGE "), ("separate", None), ("val", "1"), ("end", None)):
        r = paragraph.add_run()
        set_run_font(r, size_pt=size_pt, bold=False, italic=False)
        if kind in ("begin", "separate", "end"):
            fc = OxmlElement("w:fldChar")
            fc.set(qn("w:fldCharType"), kind)
            r._r.append(fc)
        elif kind == "instr":
            it = OxmlElement("w:instrText")
            it.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
            it.text = txt
            r._r.append(it)
        else:
            t = OxmlElement("w:t")
            t.text = txt
            r._r.append(t)


def configure_page_and_styles(doc: Document) -> None:
    """Configure A4 portrait page, 2.54 cm margins, centered footer numbering, and monochrome styles."""
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.54)
    sec.bottom_margin = Cm(2.54)
    sec.left_margin = Cm(2.54)
    sec.right_margin = Cm(2.54)
    sec.header_distance = Cm(1.27)
    sec.footer_distance = Cm(1.27)
    sec.different_first_page_header_footer = False

    fp = sec.footer.paragraphs[0] if sec.footer.paragraphs else sec.footer.add_paragraph()
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)
    add_page_number_field(fp, size_pt=11)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(12)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def add_section_heading(doc: Document, title: str, *, size_pt: float = 14) -> None:
    """Add a left-aligned bold section heading kept attached to following content."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    set_run_font(r, size_pt=size_pt, bold=True)


def add_body_paragraph(
    doc: Document,
    segments: list[tuple[str, bool, bool]],
    *,
    space_after: float = 6,
    keep_with_next: bool = False,
) -> None:
    """Add a justified 12 pt paragraph with 1.15 line spacing."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = keep_with_next
    add_formatted_runs(p, segments, size_pt=12)


def style_table_borders_and_widths(table, widths_cm: list[float]) -> None:
    """Set 0.5 pt solid black borders and exact fixed column widths."""
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tblpr = table._tbl.tblPr
    for tag in ("w:tblBorders", "w:tblW", "w:tblLayout"):
        existing = tblpr.find(qn(tag))
        if existing is not None:
            tblpr.remove(existing)

    tblpr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '  <w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '  <w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '  <w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '  <w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            '  <w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
            "</w:tblBorders>"
        )
    )
    total_dxa = int(round(sum(widths_cm) * 567))
    tblpr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    tblpr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    tbl_grid = table._tbl.tblGrid
    for gc in list(tbl_grid):
        tbl_grid.remove(gc)
    for w_cm in widths_cm:
        gc = OxmlElement("w:gridCol")
        gc.set(qn("w:w"), str(int(round(w_cm * 567))))
        tbl_grid.append(gc)

    for row in table.rows:
        for idx, w_cm in enumerate(widths_cm):
            tcpr = row.cells[idx]._tc.get_or_add_tcPr()
            tcw = tcpr.find(qn("w:tcW"))
            if tcw is None:
                tcw = OxmlElement("w:tcW")
                tcpr.insert(0, tcw)
            tcw.set(qn("w:w"), str(int(round(w_cm * 567))))
            tcw.set(qn("w:type"), "dxa")


def set_cell_style(
    cell, *, fill_hex: str | None = None, pad_x_pt: float = 4.0, pad_y_pt: float = 3.5
) -> None:
    """Set per-cell padding and optional subtle monochrome shading."""
    tcpr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, pts in (("top", pad_y_pt), ("bottom", pad_y_pt), ("left", pad_x_pt), ("right", pad_x_pt)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(int(round(pts * 20))))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tcpr.append(tc_mar)
    if fill_hex:
        tcpr.append(
            parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
        )


def add_screenshot_with_caption(
    doc: Document, img_path: Path, fig_num: int, caption_segments: list[tuple[str, bool, bool]]
) -> None:
    """Embed a centered 15.5 cm proportional screenshot followed by its caption."""
    if not img_path.exists():
        raise FileNotFoundError(f"Tangkapan layar tidak ditemukan: {img_path}")

    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.line_spacing = 1.0
    p_img.paragraph_format.keep_with_next = True

    shape = p_img.add_run().add_picture(str(img_path), width=Cm(15.5))
    pic_sppr = shape._inline.graphic.graphicData.pic.spPr
    pic_sppr.append(
        parse_xml(
            f'<a:ln {nsdecls("a")} w="6350">'
            '  <a:solidFill><a:srgbClr val="333333"/></a:solidFill>'
            '  <a:prstDash val="solid"/>'
            "</a:ln>"
        )
    )

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(10)
    p_cap.paragraph_format.line_spacing = 1.15
    add_formatted_runs(
        p_cap, [(f"Gambar {fig_num}. ", True, False)] + caption_segments, size_pt=10.5
    )


def build_identity_table(doc: Document) -> None:
    """Render the monochrome test metadata summary table on Page 1."""
    rows_data = [
        ("Institusi", [("Program Studi Teknik Informatika, Universitas Maritim Raja Ali Haji (UMRAH)", False, False)]),
        ("Mata Kuliah", [("Data Sains (Project 3)", False, False)]),
        (
            "Tim Penyusun",
            [
                ("1. Nisrina Retnosari (2401020060)\n", False, False),
                ("2. Dhiya Zarifa (2401020075)\n", False, False),
                ("3. Adib Haryadi (2401020076)\n", False, False),
                ("4. Muhammad Ghiffary Zakka Wali Andry (2401020088)", False, False),
            ],
        ),
        ("URL Aplikasi Live", [("https://skrining-diabetes-bpnn.streamlit.app/", False, False)]),
        ("Repositori Kode", [("https://github.com/deaa17/klasifikasi-diabetes-bpnn", False, False)]),
        (
            "Model Aktif",
            [
                (
                    "BPNN Skenario 3 (8-32-16-1, ReLU → Sigmoid, Regularisasi L2 + Early Stopping + "
                    "sample_weight='balanced', Recall Uji 72,22%, F1-Score 0,6446, Akurasi Uji 72,08%, "
                    "ROC-AUC 0,8094, Ambang 0,50)",
                    False,
                    False,
                )
            ],
        ),
        (
            "Metode Pengujian",
            [
                ("Black-Box Testing", False, True),
                (" (Pengujian Fungsional & Integritas ", False, False),
                ("Pipeline", False, True),
                (" Inferensi)", False, False),
            ],
        ),
        ("Tanggal Pengujian", [("13 Desember 2026", False, False)]),
    ]

    tbl = doc.add_table(rows=len(rows_data), cols=2)
    style_table_borders_and_widths(tbl, [3.80, 12.12])
    for idx, (label, val_segs) in enumerate(rows_data):
        row = tbl.rows[idx]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))

        c0, c1 = row.cells[0], row.cells[1]
        set_cell_style(c0, fill_hex="F2F2F2", pad_x_pt=5.0, pad_y_pt=3.5)
        set_cell_style(c1, fill_hex=None, pad_x_pt=5.0, pad_y_pt=3.5)
        c0.vertical_alignment = WD_ALIGN_VERTICAL.TOP
        c1.vertical_alignment = WD_ALIGN_VERTICAL.TOP

        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p0.paragraph_format.line_spacing = 1.15
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        add_formatted_runs(p0, [(label, True, False)], size_pt=10.5)

        p1 = c1.paragraphs[0]
        p1.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p1.paragraph_format.line_spacing = 1.15
        p1.paragraph_format.space_before = Pt(0)
        p1.paragraph_format.space_after = Pt(0)
        add_formatted_runs(p1, val_segs, size_pt=10.5)


def build_test_matrix_table(doc: Document) -> None:
    """Render Tabel 1 summarizing TC-01 through TC-05 in monochrome layout."""
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_cap.paragraph_format.space_before = Pt(4)
    p_cap.paragraph_format.space_after = Pt(4)
    p_cap.paragraph_format.keep_with_next = True
    add_formatted_runs(
        p_cap,
        [
            ("Tabel 1. ", True, False),
            ("Matriks Skenario dan Hasil ", False, False),
            ("Black-Box Testing", False, True),
            (" Aplikasi Live", False, False),
        ],
        size_pt=11,
    )

    headers = ["Kode", "Skenario Uji", "Data Masukan", "Hasil Diharapkan", "Hasil Aktual", "Status"]
    rows = [
        (
            "TC-01",
            "Akses Live & Tampilan Awal",
            "Akses URL https://skrining-diabetes-bpnn.streamlit.app/",
            "Halaman termuat penuh beserta sidebar 4 anggota, spesifikasi model, disclaimer, dan formulir 8 fitur.",
            "Halaman termuat utuh; sidebar menampilkan 4 anggota tim, spesifikasi model Skenario 3, dan disclaimer medis; formulir 8 fitur serta 2 tombol preset siap digunakan.",
            "Lulus (Valid)",
        ),
        (
            "TC-02",
            "Preset Profil Risiko Rendah",
            "Klik Isi Contoh Profil Risiko Rendah (Pregnancies=1, Glucose=95.0, BloodPressure=68.0, SkinThickness=22.0, Insulin=85.0, BMI=23.5, DPF=0.250, Age=25) lalu Analisis Risiko Diabetes",
            "Prediksi Outcome = 0 (risiko rendah), seluruh parameter berstatus Nilai Asli, tabel referensi klinis tampil.",
            "Prediksi Outcome = 0 (Tidak Berisiko / Risiko Rendah) dengan probabilitas 2,17%; seluruh 8 parameter berstatus Nilai Asli dan tabel referensi PERKENI 2024 / ADA 2026 tampil sesuai.",
            "Lulus (Valid)",
        ),
        (
            "TC-03",
            "Preset Profil Risiko Tinggi",
            "Klik Isi Contoh Profil Risiko Tinggi (Pregnancies=6, Glucose=168.0, BloodPressure=88.0, SkinThickness=35.0, Insulin=210.0, BMI=36.2, DPF=0.850, Age=52) lalu Analisis Risiko Diabetes",
            "Notifikasi pengisian preset muncul, prediksi Outcome = 1 (berisiko diabetes), dan indikator klinis berisiko ditandai.",
            "Konfirmasi pengisian preset tampil; prediksi Outcome = 1 (Berisiko Diabetes) probabilitas 92,77%; 8 fitur berstatus Nilai Asli dengan tanda pradiabetes/TGT (140–199 mg/dL), waspada TD (>= 80 mmHg), obesitas (>= 25 kg/m²), dan usia > 40 tahun.",
            "Lulus (Valid)",
        ),
        (
            "TC-04",
            "Imputasi Otomatis Nilai 0 Medis & IQR Capping",
            "Input manual: Pregnancies=0, Glucose=130.0, BloodPressure=0.0, SkinThickness=0.0, Insulin=500.0, BMI=0.0, DPF=0.405, Age=35",
            "Pregnancies=0 dipertahankan; nilai 0 kolom medis terimputasi median latih; Insulin=500 dipotong ke batas atas IQR 344,75.",
            "Prediksi Outcome = 0 probabilitas 41,08%; Pregnancies=0 tetap Nilai Asli; notifikasi mengubah BloodPressure (0 -> 72,0), SkinThickness (0 -> 29,0), BMI (0 -> 32,4); IQR capping memotong Insulin (500,000 -> 344,750).",
            "Lulus (Valid)",
        ),
        (
            "TC-05",
            "Input Manual Data Klinis Parsial",
            "Input manual: Pregnancies=2, Glucose=145.0, BloodPressure=84.0, SkinThickness=0.0, Insulin=0.0, BMI=31.5, DPF=0.520, Age=42",
            "SkinThickness=0 dan Insulin=0 terimputasi median latih, 6 fitur lain tetap Nilai Asli, hasil dan rujukan klinis tampil sesuai.",
            "Prediksi Outcome = 1 (Berisiko Diabetes) probabilitas 62,42%; imputasi otomatis mengisi SkinThickness (0 -> 29,0) dan Insulin (0 -> 125,0); 6 fitur lain Nilai Asli dengan tanda pradiabetes (145 mg/dL), TD waspada (84 mmHg), dan obesitas (31,5 kg/m²).",
            "Lulus (Valid)",
        ),
    ]

    widths = [1.25, 2.35, 3.55, 3.15, 4.12, 1.50]
    tbl = doc.add_table(rows=len(rows) + 1, cols=6)
    style_table_borders_and_widths(tbl, widths)

    hdr = tbl.rows[0]
    hdr_trpr = hdr._tr.get_or_add_trPr()
    hdr_trpr.append(OxmlElement("w:tblHeader"))
    hdr_trpr.append(OxmlElement("w:cantSplit"))
    for c_idx, h_txt in enumerate(headers):
        cell = hdr.cells[c_idx]
        set_cell_style(cell, fill_hex="F2F2F2", pad_x_pt=3.5, pad_y_pt=4.0)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        cp = cell.paragraphs[0]
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.paragraph_format.line_spacing = 1.05
        cp.paragraph_format.space_before = Pt(0)
        cp.paragraph_format.space_after = Pt(0)
        add_formatted_runs(cp, [(h_txt, True, False)], size_pt=10)

    for r_idx, r_vals in enumerate(rows, start=1):
        row = tbl.rows[r_idx]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for c_idx, val in enumerate(r_vals):
            cell = row.cells[c_idx]
            set_cell_style(cell, fill_hex=None, pad_x_pt=3.5, pad_y_pt=3.5)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
            cp = cell.paragraphs[0]
            cp.alignment = (
                WD_ALIGN_PARAGRAPH.CENTER if c_idx in (0, 5) else WD_ALIGN_PARAGRAPH.LEFT
            )
            cp.paragraph_format.line_spacing = 1.05
            cp.paragraph_format.space_before = Pt(0)
            cp.paragraph_format.space_after = Pt(0)
            add_formatted_runs(cp, [(val, c_idx in (0, 5), False)], size_pt=10)


def generate_testing_docx(docx_path: Path) -> None:
    """Create the complete Black-Box Testing documentation DOCX."""
    doc = Document()
    configure_page_and_styles(doc)

    # Judul Utama & Subjudul
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(4)
    p_title.paragraph_format.line_spacing = 1.15
    add_formatted_runs(
        p_title, [("DOKUMENTASI HASIL PENGUJIAN APLIKASI", True, False)], size_pt=16
    )

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(0)
    p_sub.paragraph_format.space_after = Pt(14)
    p_sub.paragraph_format.line_spacing = 1.15
    add_formatted_runs(
        p_sub,
        [
            (
                "Sistem Skrining Awal Risiko Diabetes Melitus Berbasis Backpropagation Neural Network (BPNN)",
                False,
                True,
            )
        ],
        size_pt=12,
    )

    # Bagian 1: Identitas Pengujian
    add_section_heading(doc, "1. Identitas Pengujian", size_pt=14)
    build_identity_table(doc)

    # Bagian 2: Ringkasan & Matriks Pengujian
    add_section_heading(doc, "2. Ringkasan Skenario dan Matriks Hasil Pengujian", size_pt=14)
    add_body_paragraph(
        doc,
        [
            ("Pengujian fungsional berbasis ", False, False),
            ("Black-Box Testing", False, True),
            (
                " dilakukan secara langsung pada aplikasi yang telah dideploy di Streamlit Community Cloud "
                "(https://skrining-diabetes-bpnn.streamlit.app/). Pengujian berfokus pada kestabilan tampilan, "
                "ketepatan mekanisme tombol contoh cepat (",
                False,
                False,
            ),
            ("preset", False, True),
            ("), konsistensi imputasi nilai 0 pada lima kolom medis, pembatasan pencilan (", False, False),
            ("IQR capping", False, True),
            (
                "), serta keakuratan keluaran probabilitas model BPNN Skenario 3 pada lima skenario uji "
                "sebagaimana dirangkum pada Tabel 1.",
                False,
                False,
            ),
        ],
    )
    build_test_matrix_table(doc)

    # Bagian 3: Bukti Visual Pengujian per Skenario (Gambar 1 s.d. Gambar 8)
    add_section_heading(doc, "3. Bukti Visual Pengujian per Skenario", size_pt=14)

    scenarios = [
        {
            "heading": "3.1 TC-01 — Akses Live dan Tampilan Awal",
            "analysis": [
                (
                    "Pengaksesan tautan produksi https://skrining-diabetes-bpnn.streamlit.app/ berhasil memuat "
                    "antarmuka utama secara utuh tanpa galat pemuatan berkas maupun artefak model. Bilah sisi (",
                    False,
                    False,
                ),
                ("sidebar", False, True),
                (
                    ") menampilkan daftar lengkap empat anggota tim, ringkasan metrik kinerja model BPNN Skenario 3, "
                    "serta ",
                    False,
                    False,
                ),
                ("disclaimer", False, True),
                (
                    " medis, sedangkan area utama menyediakan dua tombol contoh profil pasien dan delapan bidang "
                    "input parameter klinis yang siap diisi.",
                    False,
                    False,
                ),
            ],
            "figures": [
                (
                    SHOTS_DIR / "gambar_1_tc01_awal.png",
                    1,
                    [
                        ("Tampilan awal aplikasi ", False, False),
                        ("live", False, True),
                        (" pada Streamlit Community Cloud beserta ", False, False),
                        ("sidebar", False, True),
                        (" identitas empat anggota tim dan spesifikasi model.", False, False),
                    ],
                )
            ],
        },
        {
            "heading": "3.2 TC-02 — Preset Profil Risiko Rendah",
            "analysis": [
                (
                    "Ketika tombol ",
                    False,
                    False,
                ),
                ("Isi Contoh Profil Risiko Rendah", False, True),
                (
                    " dijalankan dan dianalisis, sistem mengeluarkan status ",
                    False,
                    False,
                ),
                ("Tidak Berisiko / Risiko Rendah (Outcome = 0)", True, False),
                (
                    " dengan probabilitas risiko ",
                    False,
                    False,
                ),
                ("2,17%", True, False),
                (
                    ". Seluruh delapan fitur tercatat diproses dengan status ",
                    False,
                    False,
                ),
                ("Nilai Asli", False, True),
                (
                    " tanpa imputasi maupun pemangkasan, disertai tabel perbandingan ambang klinis PERKENI 2024 dan ADA 2026 "
                    "yang menempatkan glukosa (95,0 mg/dL) serta tekanan darah (68,0 mmHg) pada rentang normal.",
                    False,
                    False,
                ),
            ],
            "figures": [
                (
                    SHOTS_DIR / "gambar_2_tc02_hasil.png",
                    2,
                    [
                        ("Hasil prediksi ", False, False),
                        ("Preset", False, True),
                        (" Profil Risiko Rendah (probabilitas 2,17%, ", False, False),
                        ("Outcome", False, True),
                        (" = 0) beserta tabel referensi klinis.", False, False),
                    ],
                )
            ],
        },
        {
            "heading": "3.3 TC-03 — Preset Profil Risiko Tinggi",
            "analysis": [
                (
                    "Penekanan tombol ",
                    False,
                    False,
                ),
                ("Isi Contoh Profil Risiko Tinggi", False, True),
                (
                    " mengisi seluruh delapan parameter berisiko dan menampilkan notifikasi konfirmasi sebelum proses "
                    "analisis dijalankan. Setelah dieksekusi, model memprediksi status ",
                    False,
                    False,
                ),
                ("Berisiko Diabetes (Outcome = 1)", True, False),
                (" dengan probabilitas ", False, False),
                ("92,77%", True, False),
                (
                    ", serta menandai indikator glukosa pradiabetes/TGT (140–199 mg/dL), tekanan darah kategori "
                    "waspada (>= 80 mmHg), obesitas (IMT >= 25 kg/m²), dan usia sasaran skrining PERKENI (> 40 tahun).",
                    False,
                    False,
                ),
            ],
            "figures": [
                (
                    SHOTS_DIR / "gambar_3_tc03_form.png",
                    3,
                    [
                        ("Pengisian otomatis formulir ", False, False),
                        ("Preset", False, True),
                        (" Profil Risiko Tinggi beserta pesan konfirmasi sistem.", False, False),
                    ],
                ),
                (
                    SHOTS_DIR / "gambar_4_tc03_hasil.png",
                    4,
                    [
                        ("Hasil prediksi Profil Risiko Tinggi (probabilitas 92,77%, ", False, False),
                        ("Outcome", False, True),
                        (" = 1) dan tabel perbandingan referensi klinis.", False, False),
                    ],
                ),
            ],
        },
        {
            "heading": "3.4 TC-04 — Imputasi Otomatis Nilai 0 Medis dan IQR Capping",
            "analysis": [
                (
                    "Skenario ini menguji ketahanan prapemrosesan menggunakan masukan manual berisi angka 0 pada "
                    "Pregnancies (0), tiga kolom medis kosong (BloodPressure = 0,0, SkinThickness = 0,0, BMI = 0,0), serta "
                    "nilai ekstrem Insulin = 500,0. Aplikasi mempertahankan Pregnancies = 0 sebagai ",
                    False,
                    False,
                ),
                ("Nilai Asli", False, True),
                (
                    ", mengimputasi tiga kolom medis memakai median data latih (72,0; 29,0; dan 32,4), memangkas "
                    "Insulin ke batas atas IQR (344,750), menampilkan notifikasi transparan atas kedua penyesuaian "
                    "tersebut, dan menghasilkan prediksi ",
                    False,
                    False,
                ),
                ("Outcome = 0", True, False),
                (" sebesar ", False, False),
                ("41,08%", True, False),
                (".", False, False),
            ],
            "figures": [
                (
                    SHOTS_DIR / "gambar_5_tc04_form.png",
                    5,
                    [
                        (
                            "Masukan manual TC-04 dengan nilai 0 pada fitur medis dan nilai ekstrem Insulin = 500,0.",
                            False,
                            False,
                        )
                    ],
                ),
                (
                    SHOTS_DIR / "gambar_6_tc04_hasil.png",
                    6,
                    [
                        (
                            "Hasil prediksi TC-04 (probabilitas 41,08%, ",
                            False,
                            False,
                        ),
                        ("Outcome", False, True),
                        (" = 0) beserta notifikasi imputasi median, ", False, False),
                        ("IQR capping", False, True),
                        (", dan status tabel prapemrosesan.", False, False),
                    ],
                ),
            ],
        },
        {
            "heading": "3.5 TC-05 — Input Manual Data Klinis Parsial",
            "analysis": [
                (
                    "Pada uji masukan parsial (Pregnancies = 2, Glucose = 145,0, BloodPressure = 84,0, BMI = 31,5, "
                    "DPF = 0,520, Age = 42, serta SkinThickness = 0,0 dan Insulin = 0,0), sistem otomatis mengganti "
                    "kedua fitur yang tidak tersedia dengan median data latih (29,0 mm dan 125,0 μU/mL) sambil membiarkan "
                    "enam fitur lainnya tetap sebagai ",
                    False,
                    False,
                ),
                ("Nilai Asli", False, True),
                (
                    ". Model menghasilkan prediksi ",
                    False,
                    False,
                ),
                ("Berisiko Diabetes (Outcome = 1)", True, False),
                (" dengan probabilitas ", False, False),
                ("62,42%", True, False),
                (
                    " selaras dengan indikator klinis pradiabetes (145 mg/dL), tekanan darah waspada (84 mmHg), "
                    "dan obesitas (IMT 31,5 kg/m²).",
                    False,
                    False,
                ),
            ],
            "figures": [
                (
                    SHOTS_DIR / "gambar_7_tc05_form.png",
                    7,
                    [
                        ("Masukan manual TC-05 dengan profil klinis parsial (SkinThickness = 0,0 dan Insulin = 0,0).", False, False)
                    ],
                ),
                (
                    SHOTS_DIR / "gambar_8_tc05_hasil.png",
                    8,
                    [
                        ("Hasil prediksi TC-05 (probabilitas 62,42%, ", False, False),
                        ("Outcome", False, True),
                        (" = 1) dan notifikasi imputasi otomatis ", False, False),
                        ("SkinThickness", False, True),
                        (" serta ", False, False),
                        ("Insulin", False, True),
                        (".", False, False),
                    ],
                ),
            ],
        },
    ]

    for sc in scenarios:
        add_section_heading(doc, sc["heading"], size_pt=12)
        add_body_paragraph(doc, sc["analysis"], space_after=4)
        for img_path, fig_num, cap_segs in sc["figures"]:
            add_screenshot_with_caption(doc, img_path, fig_num, cap_segs)

    # Bagian 4: Kesimpulan Pengujian
    add_section_heading(doc, "4. Kesimpulan Pengujian", size_pt=14)
    add_body_paragraph(
        doc,
        [
            ("Seluruh lima skenario pengujian ", False, False),
            ("Black-Box Testing", False, True),
            (
                " (5/5 atau 100%) pada lingkungan produksi Streamlit Community Cloud dinyatakan ",
                False,
                False,
            ),
            ("Lulus (Valid)", True, False),
            (". Hasil pengujian membuktikan bahwa sinkronisasi antara ", False, False),
            ("pipeline", False, True),
            (
                " prapemrosesan (preprocess_config.json dan scaler.joblib) dengan model BPNN Skenario 3 "
                "(best_bpnn_model.joblib) berjalan konsisten tanpa kebocoran data maupun galat inferensi, sehingga "
                "aplikasi purwarupa layak digunakan untuk demonstrasi skrining awal risiko diabetes melitus.",
                False,
                False,
            ),
        ],
        space_after=0,
    )

    doc.save(str(docx_path))


def export_docx_to_pdf_via_word(docx_path: Path, pdf_path: Path) -> None:
    """Convert DOCX to an identical layout PDF using an isolated Word COM instance."""
    if os.name != "nt":
        raise RuntimeError("Word COM hanya didukung pada sistem operasi Windows.")
    ps_script = r"""
$ErrorActionPreference = 'Stop'
$docxPath = $env:IN_DOCX_PATH
$pdfPath = $env:OUT_PDF_PATH
$before = @(Get-Process WINWORD -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
$word = New-Object -ComObject Word.Application
$after = @(Get-Process WINWORD -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)
$spawned = @($after | Where-Object { $before -notcontains $_ })
$doc = $null
try {
    $word.Visible = $false
    $word.DisplayAlerts = 0
    $doc = $word.Documents.Open($docxPath, $false, $true)
    $doc.ExportAsFixedFormat($pdfPath, 17)
    Write-Host ("PDF exported pages=" + $doc.ComputeStatistics(2))
} finally {
    if ($doc -ne $null) { try { $doc.Close($false) } catch {} }
    if ($spawned.Count -gt 0) { try { $word.Quit() } catch {} }
    [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
}
"""
    env = os.environ.copy()
    env["IN_DOCX_PATH"] = str(docx_path.resolve())
    env["OUT_PDF_PATH"] = str(pdf_path.resolve())
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Gagal ekspor PDF via Word COM: {proc.stderr.strip()}")
    print(proc.stdout.strip())


if __name__ == "__main__":
    generate_testing_docx(OUT_DOCX)
    print(f"DOCX generated: {OUT_DOCX} ({OUT_DOCX.stat().st_size} bytes)")
    export_docx_to_pdf_via_word(OUT_DOCX, OUT_PDF)
    print(f"PDF generated : {OUT_PDF} ({OUT_PDF.stat().st_size} bytes)")
