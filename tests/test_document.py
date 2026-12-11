"""The document tab's parts that need neither NumPy nor the model.

Thai clean-up, the table heuristic, Markdown rendering, the installer's
bookkeeping and the server's refusals all run here on any machine, including
one that has never installed the OCR packages.  The engine itself is tested in
``test_ocr_engine.py``.
"""

import zipfile
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest

from thairepair import ocr, pandoc, webgui
from thairepair.convert import md_to_docx
from thairepair.document import (
    Page,
    Paragraph,
    Piece,
    Table,
    canonical,
    cells,
    clean,
    fix_scripts,
    layout,
    render_markdown,
)

WHEN = datetime(2026, 12, 11, 9, 30)

#: Line height used by every synthetic page below.
H = 30.0


def _row(top: float, *spans: tuple[str, float, float]) -> list[Piece]:
    """A row of pieces at ``top``, each given as (text, left, right)."""
    return [Piece(text, left, right, top, top + H) for text, left, right in spans]


def _prose(top: float, text: str) -> list[Piece]:
    return _row(top, (text, 100, 900))


# --- Thai clean-up ----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("นํ้า", "น้ำ"),  # nikhahit + tone + aa, typed in the old order
        ("น้ํา", "น้ำ"),  # and in the other
        ("เเละ", "และ"),  # two sara e for sara ae
        ("ก​ข", "กข"),  # zero-width space dropped
        ("ก", "่ก"),  # a legacy shifted tone mark mapped back
        ("  ก   ข  ", "ก ข"),
    ],
)
def test_canonical_gives_one_spelling(raw: str, expected: str) -> None:
    assert canonical(raw) == expected


def test_canonical_never_decomposes_sara_am() -> None:
    assert canonical("คำ") == "คำ"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("W.ศ. ๒๕๖๙", "พ.ศ. ๒๕๖๙"), ("๗o.๘๒", "๗๐.๘๒"), ("Windows 11", "Windows 11")],
)
def test_look_alike_scripts_are_undone_only_inside_thai(raw: str, expected: str) -> None:
    assert fix_scripts(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("88,226,21", "88,226.21"), ("280,00", "280.00"), ("15,000", "15,000"), ("1,5", "1,5")],
)
def test_a_decimal_comma_becomes_a_point(raw: str, expected: str) -> None:
    assert clean(raw) == expected


# --- cells and tables -------------------------------------------------------


def test_close_pieces_of_a_row_are_one_cell() -> None:
    row = _row(0, ("ค่า", 100, 160), ("วัสดุ", 170, 260), ("15,000", 600, 700))
    assert [c.text for c in cells(row, H)] == ["ค่า วัสดุ", "15,000"]


def test_running_text_is_one_paragraph_with_its_lines() -> None:
    page = Page([_prose(0, "บรรทัดแรก"), _prose(35, "บรรทัดสอง")], H)
    assert layout(page) == [Paragraph(["บรรทัดแรก", "บรรทัดสอง"])]


def test_a_wide_gap_between_rows_starts_a_paragraph() -> None:
    page = Page([_prose(0, "หัวเรื่อง"), _prose(100, "เนื้อความ")], H)
    assert layout(page) == [Paragraph(["หัวเรื่อง"]), Paragraph(["เนื้อความ"])]


def test_reading_moving_back_up_starts_a_paragraph() -> None:
    """The next column of a two-column page begins higher than the last line."""
    page = Page([_prose(0, "ก"), _prose(35, "ข"), _prose(0, "ค")], H)
    assert layout(page) == [Paragraph(["ก", "ข"]), Paragraph(["ค"])]


def test_aligned_rows_become_a_table() -> None:
    page = Page(
        [
            _prose(0, "รายการค่าใช้จ่าย"),
            _row(60, ("ลำดับ", 100, 180), ("รายการ", 260, 400), ("จำนวนเงิน", 760, 900)),
            _row(100, ("1", 100, 115), ("ค่าวัสดุ", 260, 380), ("15,000", 820, 900)),
            _row(140, ("2", 100, 115), ("ค่าเดินทาง", 260, 420), ("28,500", 820, 900)),
            _prose(220, "รับทราบ"),
        ],
        H,
    )
    assert layout(page) == [
        Paragraph(["รายการค่าใช้จ่าย"]),
        Table(
            [
                ["ลำดับ", "รายการ", "จำนวนเงิน"],
                ["1", "ค่าวัสดุ", "15,000"],
                ["2", "ค่าเดินทาง", "28,500"],
            ]
        ),
        Paragraph(["รับทราบ"]),
    ]


def test_a_missing_cell_is_left_empty_in_its_column() -> None:
    page = Page(
        [
            _row(0, ("ก", 100, 150), ("ข", 300, 350), ("ค", 600, 650)),
            _row(40, ("ง", 100, 150), ("จ", 600, 650)),
            _row(80, ("ฉ", 100, 150), ("ช", 300, 350), ("ซ", 600, 650)),
        ],
        H,
    )
    assert layout(page) == [Table([["ก", "ข", "ค"], ["ง", "", "จ"], ["ฉ", "ช", "ซ"]])]


def test_a_header_spanning_two_columns_does_not_merge_them() -> None:
    page = Page(
        [
            _row(0, ("ชื่อ", 100, 200), ("งบประมาณ ปี 2569 และ 2570", 300, 800)),
            _row(40, ("ก", 100, 150), ("10", 300, 400), ("20", 700, 800)),
            _row(80, ("ข", 100, 150), ("30", 300, 400), ("40", 700, 800)),
            _row(120, ("ค", 100, 150), ("50", 300, 400), ("60", 700, 800)),
        ],
        H,
    )
    [block] = layout(page)
    assert block == Table(
        [
            ["ชื่อ", "งบประมาณ ปี 2569 และ 2570", ""],
            ["ก", "10", "20"],
            ["ข", "30", "40"],
            ["ค", "50", "60"],
        ]
    )


def test_a_single_wrapped_row_inside_a_table_stays_in_it() -> None:
    page = Page(
        [
            _row(0, ("1", 100, 115), ("ค่าวัสดุ", 260, 380), ("15,000", 820, 900)),
            _row(35, ("สำนักงาน", 260, 380)),
            _row(80, ("2", 100, 115), ("ค่าเดินทาง", 260, 420), ("28,500", 820, 900)),
        ],
        H,
    )
    assert layout(page) == [
        Table([["1", "ค่าวัสดุ", "15,000"], ["", "สำนักงาน", ""], ["2", "ค่าเดินทาง", "28,500"]])
    ]


def test_cells_closer_than_the_cell_gap_are_split_by_the_columns() -> None:
    """A narrow table's long description can nearly touch the amount beside it."""
    page = Page(
        [
            _row(0, ("ลำดับ", 60, 120), ("รายการ", 190, 260), ("จำนวนเงิน", 330, 490)),
            _row(50, ("1", 60, 80), ("เครื่องคอมพิวเตอร์", 140, 312), ("25,000", 326, 410)),
            _row(100, ("2", 60, 85), ("เก้าอี้", 140, 275), ("3,500", 326, 400)),
        ],
        H,
    )
    assert layout(page) == [
        Table(
            [
                ["ลำดับ", "รายการ", "จำนวนเงิน"],
                ["1", "เครื่องคอมพิวเตอร์", "25,000"],
                ["2", "เก้าอี้", "3,500"],
            ]
        )
    ]


def test_a_full_width_line_between_tables_is_not_a_cell() -> None:
    """A "รวม" line or caption between two tables ends the first one."""
    page = Page(
        [
            _row(0, ("1", 100, 115), ("ค่าวัสดุ", 260, 380), ("15,000", 820, 900)),
            _row(40, ("2", 100, 115), ("ค่าเดินทาง", 260, 420), ("28,500", 820, 900)),
            _prose(80, "หมายเหตุ ค่าใช้จ่ายทั้งหมดเบิกจากงบประมาณประจำปี"),
            _row(120, ("ลงชื่อ ผู้เสนอ", 100, 400), ("ลงชื่อ ผู้อนุมัติ", 600, 900)),
            _row(160, ("(นายสมชาย)", 100, 400), ("(นางสมศรี)", 600, 900)),
        ],
        H,
    )
    blocks = layout(page)
    assert blocks[0] == Table([["1", "ค่าวัสดุ", "15,000"], ["2", "ค่าเดินทาง", "28,500"]])
    assert blocks[1] == Paragraph(["หมายเหตุ ค่าใช้จ่ายทั้งหมดเบิกจากงบประมาณประจำปี"])


def test_a_wide_vertical_gap_ends_a_table() -> None:
    page = Page(
        [
            _row(0, ("ก", 100, 150), ("ข", 600, 650)),
            _row(40, ("ค", 100, 150), ("ง", 600, 650)),
            _row(200, ("จ", 100, 150), ("ฉ", 600, 650)),
            _row(240, ("ช", 100, 150), ("ซ", 600, 650)),
        ],
        H,
    )
    assert layout(page) == [Table([["ก", "ข"], ["ค", "ง"]]), Table([["จ", "ฉ"], ["ช", "ซ"]])]


def test_one_row_with_two_cells_is_not_a_table() -> None:
    """A letter's "ที่ ..." beside its date is a line of text, not a table."""
    page = Page(
        [_row(0, ("ที่ ศธ 0123", 100, 300), ("11 ธันวาคม 2569", 700, 900)), _prose(40, "เรื่อง")],
        H,
    )
    assert layout(page) == [Paragraph(["ที่ ศธ 0123 11 ธันวาคม 2569", "เรื่อง"])]


def test_no_text_is_lost_between_reading_and_layout() -> None:
    page = Page(
        [
            _prose(0, "หัว"),
            _row(50, ("ก", 100, 150), ("ข", 600, 650)),
            _row(90, ("ค", 100, 150), ("ง", 600, 650)),
            _row(125, ("จ", 300, 350)),
            _prose(300, "ท้าย"),
        ],
        H,
    )
    found: list[str] = []
    for block in layout(page):
        rows = block.rows if isinstance(block, Table) else [block.lines]
        found += [cell for row in rows for cell in row if cell]
    assert sorted(found) == sorted(["หัว", "ก", "ข", "ค", "ง", "จ", "ท้าย"])


# --- Markdown ---------------------------------------------------------------


def _render(pages: list[list[Paragraph | Table]], source: str = "scan.pdf") -> str:
    return render_markdown(pages, source=source, model="test-model", when=WHEN)


def test_a_table_is_a_pipe_table_with_its_first_row_as_header() -> None:
    markdown = _render([[Table([["ก", "ข"], ["1", "a|b"]])]])
    assert "| ก | ข |\n| --- | --- |\n| 1 | a\\|b |\n" in markdown


def test_each_line_of_a_paragraph_stays_a_line() -> None:
    markdown = _render([[Paragraph(["บรรทัดแรก", "บรรทัดสอง"])]])
    assert "บรรทัดแรก\\\nบรรทัดสอง\n" in markdown


@pytest.mark.parametrize(
    ("line", "expected"),
    [("1. ข้อแรก", "1\\. ข้อแรก"), ("- ขีด", "\\- ขีด"), ("# ไม่ใช่หัวข้อ", "\\# ไม่ใช่หัวข้อ")],
)
def test_what_would_start_a_list_or_heading_is_literal(line: str, expected: str) -> None:
    assert f"\n{expected}\n" in _render([[Paragraph([line])]])


def test_pages_are_numbered_only_when_there_are_several() -> None:
    one = _render([[Paragraph(["ก"])]])
    two = _render([[Paragraph(["ก"])], [Paragraph(["ข"])]])
    assert "## ข้อความ" in one and "## หน้า" not in one
    assert "## หน้า 1" in two and "## หน้า 2" in two


def test_an_empty_page_says_so() -> None:
    assert "no text was found on this page" in _render([[]])


def test_the_details_name_the_file_and_the_page_count() -> None:
    markdown = _render([[], []], source="รายงาน.pdf")
    assert markdown.startswith("# รายงาน\n")
    assert "| ไฟล์ต้นฉบับ | รายงาน.pdf |" in markdown
    assert "| จำนวนหน้า | 2 |" in markdown


@pytest.mark.skipif(pandoc.find() is None, reason="pandoc not installed")
def test_tables_survive_into_word() -> None:
    markdown = _render([[Paragraph(["ก", "ข"]), Table([["ก", "ข"], ["1", "2"]])]])
    with zipfile.ZipFile(BytesIO(md_to_docx(markdown))) as archive:
        body = archive.read("word/document.xml").decode("utf-8")
    # The details table and the page's table.
    assert body.count("<w:tbl>") == 2
    # The hard break between the paragraph's two lines.
    assert "<w:br />" in body or "<w:br/>" in body


# --- the installer ----------------------------------------------------------


def test_requirements_file_lists_every_package_the_tab_checks() -> None:
    listed = ocr.REQUIREMENTS.read_text(encoding="utf-8")
    for dist in ocr.PACKAGES.values():
        assert f"\n{dist}>=" in listed, dist


def test_the_download_size_shown_matches_the_pinned_files() -> None:
    assert 5 <= ocr.DOWNLOAD_MB <= 10


def test_the_model_folder_is_named_for_its_revision() -> None:
    assert ocr.REVISION[:12] in ocr.MODEL_DIR.name


def test_an_empty_folder_is_not_an_installed_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ocr, "MODEL_DIR", tmp_path)
    assert not ocr.model_installed()


def test_install_does_not_refetch_files_already_in_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ocr, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(ocr, "missing_packages", lambda: [])
    for item in ocr.MODEL_FILES:
        (tmp_path / item.name).write_bytes(b"\0" * item.size)

    fetched: list[str] = []

    def download(item: ocr.ModelFile, report: Any) -> None:
        fetched.append(item.name)

    monkeypatch.setattr(ocr, "_download", download)
    monkeypatch.setattr(pandoc, "find", lambda refresh=False: Path("pandoc"))
    ocr.install()
    assert fetched == []
    assert ocr.model_installed()


def test_install_fetches_only_what_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ocr, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(ocr, "missing_packages", lambda: [])
    first, *rest = ocr.MODEL_FILES
    for item in rest:
        (tmp_path / item.name).write_bytes(b"\0" * item.size)

    fetched: list[str] = []

    def download(item: ocr.ModelFile, report: Any) -> None:
        fetched.append(item.name)

    monkeypatch.setattr(ocr, "_download", download)
    monkeypatch.setattr(pandoc, "find", lambda refresh=False: Path("pandoc"))
    ocr.install()
    assert fetched == [first.name]


# --- the server -------------------------------------------------------------


def test_capabilities_name_everything_the_page_reads() -> None:
    caps = webgui.ocr_capabilities()
    assert set(caps) == {
        "ready",
        "missing_packages",
        "model",
        "docx",
        "download_mb",
        "model_name",
        "model_url",
        "license_url",
    }
    assert isinstance(caps["ready"], bool)


def test_an_upload_before_setup_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ocr, "ready", lambda: False)
    with pytest.raises(ValueError, match="not installed"):
        webgui.ocr_upload(b"%PDF-1.7", "scan.pdf")


def test_an_empty_upload_is_refused() -> None:
    with pytest.raises(ValueError, match="empty"):
        webgui.ocr_upload(b"", "scan.pdf")


def test_a_scanned_pdf_has_a_higher_ceiling_than_text() -> None:
    assert webgui.UPLOAD_LIMITS["/ocr"] >= 200 * 1024 * 1024 > webgui.MAX_BYTES
