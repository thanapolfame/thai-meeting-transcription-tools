"""The OCR engine: input decoding, geometry, the line filter, and reading.

Skipped as a whole where the packages from ``requirements-ocr.txt`` are absent,
so the suite still passes on a machine that only repairs transcripts.  Reading
real pages needs the downloaded model, and those tests skip on their own when
it is missing.

The fixtures in ``tests/fixtures`` were drawn with Pillow in Tahoma, without
complex-script shaping: a title, two lines of text, a ruled three-column table
and a closing line.  ``thai-document.pdf`` is that page twice, 1-bit, the
second time turned 4 degrees, as a skewed scan would be.  The wording avoids a
tone mark stacked on an upper vowel, which basic text layout draws wrong.
"""

import importlib.util
import re
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("onnxruntime")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from thairepair import ocr, ocr_engine  # noqa: E402
from thairepair.document import Paragraph, Table, layout  # noqa: E402

needs_pdfium = pytest.mark.skipif(
    importlib.util.find_spec("pypdfium2") is None, reason="pypdfium2 not installed"
)
needs_model = pytest.mark.skipif(not ocr.ready(), reason="OCR model not installed")

FIXTURES = Path(__file__).parent / "fixtures"
PAGE = FIXTURES / "thai-page.png"
PDF = FIXTURES / "thai-document.pdf"
#: Rendered by WebKit, so its Thai is shaped as a word processor would: stacked
#: tone marks, a narrow table whose cells sit closer than CELL_GAP.
SHAPED = FIXTURES / "thai-shaped.png"

TABLE = [
    ["ลำดับ", "รายการ", "จำนวนเงิน"],
    ["1", "ค่าวัสดุสำนักงาน", "15,000"],
    ["2", "ค่าเดินทางไปราชการ", "28,500"],
    ["3", "ค่าซ่อมแซมครุภัณฑ์", "9,750"],
]


def _png(image: ocr_engine.Image | np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


# --- input ------------------------------------------------------------------


def test_an_image_is_one_bgr_page() -> None:
    pages = list(ocr_engine.pages(PAGE.read_bytes()))
    assert len(pages) == 1
    assert pages[0].ndim == 3 and pages[0].shape[2] == 3 and pages[0].dtype == np.uint8


@needs_pdfium
def test_every_page_of_a_pdf_is_rendered() -> None:
    pages = list(ocr_engine.pages(PDF.read_bytes()))
    assert len(pages) == 2
    # 150 DPI fixture rendered at PDF_DPI: an A4-ish width well over 1,500 px.
    assert all(p.shape[1] > 1500 and p.shape[2] == 3 for p in pages)


@needs_pdfium
def test_a_broken_pdf_is_refused_with_a_reason() -> None:
    with pytest.raises(ValueError, match="PDF"):
        list(ocr_engine.pages(b"%PDF-1.7\nnot really"))


def test_junk_is_refused_with_a_reason() -> None:
    with pytest.raises(ValueError, match="not an image"):
        list(ocr_engine.pages(b"hello, world"))


def test_a_transparent_image_is_laid_on_white() -> None:
    """Black text on a transparent background must not become black on black."""
    rgba = np.zeros((20, 20, 4), dtype=np.uint8)
    rgba[5:15, 5:15, 3] = 255  # an opaque black square; the rest transparent
    [page] = ocr_engine.pages(_png(rgba))
    assert page[0, 0].tolist() == [255, 255, 255]
    assert page[10, 10].tolist() == [0, 0, 0]


def test_a_grey_image_becomes_three_channels() -> None:
    [page] = ocr_engine.pages(_png(np.full((10, 10), 200, dtype=np.uint8)))
    assert page.shape == (10, 10, 3)


# --- geometry ---------------------------------------------------------------


def test_points_are_ordered_from_the_top_left_clockwise() -> None:
    shuffled = np.array([[10, 5], [0, 0], [0, 5], [10, 0]], dtype=np.float32)
    assert ocr_engine.order_points(shuffled).tolist() == [[0, 0], [10, 0], [10, 5], [0, 5]]


def test_a_line_is_cut_where_it_has_a_wide_blank() -> None:
    """Two table cells the detector ran together come back as two boxes."""
    image = np.full((40, 600, 3), 255, dtype=np.uint8)
    image[10:30, 10:150] = 0
    image[10:30, 400:590] = 0
    box = np.array([[0, 0], [599, 0], [599, 39], [0, 39]], dtype=np.float32)
    pieces = ocr_engine.split_line(image, box)
    assert len(pieces) == 2
    assert pieces[0][:, 0].max() < 300 < pieces[1][:, 0].min()


def test_a_line_with_word_spacing_is_not_cut() -> None:
    image = np.full((40, 600, 3), 255, dtype=np.uint8)
    for x in range(10, 590, 60):
        image[10:30, x : x + 45] = 0
    box = np.array([[0, 0], [599, 0], [599, 39], [0, 39]], dtype=np.float32)
    assert len(ocr_engine.split_line(image, box)) == 1


def test_a_tilted_page_measures_its_tilt() -> None:
    angle = np.radians(4.0)
    direction = np.array([np.cos(angle), np.sin(angle)], dtype=np.float32)
    down = np.array([-np.sin(angle), np.cos(angle)], dtype=np.float32)
    boxes = []
    for k in range(5):
        origin = np.array([50.0, 50.0 + 60 * k], dtype=np.float32)
        a, b = origin, origin + 600 * direction
        boxes.append(np.array([a, b, b + 30 * down, a + 30 * down], dtype=np.float32))
    assert ocr_engine.page_skew(boxes) == pytest.approx(4.0, abs=0.01)


def test_no_crop_is_padded_far_past_its_own_width() -> None:
    """A lone digit batched with full lines read as junk; see ``_batches``."""
    ratios = [0.8, 0.9, 1.4, 12.0, 14.0, 30.0, 31.0]
    batches = ocr_engine._batches(ratios)
    assert sorted(i for batch in batches for i in batch) == list(range(len(ratios)))
    for batch in batches:
        widest = max(ratios[i] for i in batch)
        assert all(widest <= ocr_engine.REC_PAD_LIMIT * max(ratios[i], 1.0) for i in batch)


# --- the line filter --------------------------------------------------------


def test_a_lone_digit_standing_as_tall_as_text_is_kept() -> None:
    assert ocr_engine.drop_reason("2", 0.99, height_ratio=1.0) is None


def test_a_lone_digit_that_is_a_speck_is_dropped() -> None:
    assert ocr_engine.drop_reason("9", 0.99, height_ratio=0.3) == "too_short"


def test_a_low_confidence_line_is_dropped() -> None:
    assert ocr_engine.drop_reason("ข้อความ", 0.5, height_ratio=1.0) == "low_confidence"


def test_a_stamp_reading_as_broken_thai_is_dropped() -> None:
    assert ocr_engine.drop_reason("ูี้ซ์ ริ ร้ร้ ไ้", 0.85, height_ratio=1.0) == "invalid_thai"


def test_thai_latin_mixtures_are_counted_inside_thai_words_only() -> None:
    assert ocr_engine.mixed("lละพลNSะทU") == 4
    assert ocr_engine.mixed("ระบบ Windows") == 0


# --- reading real pages -----------------------------------------------------


@needs_model
def test_a_page_with_a_table_reads_as_text_and_a_table() -> None:
    [image] = ocr_engine.pages(PAGE.read_bytes())
    blocks = layout(ocr_engine.reader().read(image))
    tables = [b for b in blocks if isinstance(b, Table)]
    text = [line for b in blocks if isinstance(b, Paragraph) for line in b.lines]
    assert tables == [Table(TABLE)]
    assert text[0] == "รายงานการประชุมคณะกรรมการ"
    assert text[-1] == "คณะกรรมการรับทราบและอนุมัติตามเสนอ"


@needs_model
@needs_pdfium
def test_a_skewed_scan_keeps_its_table_rows_together() -> None:
    scan = ocr_engine.read_document(PDF.read_bytes(), "scan.pdf")
    assert scan.pages == 2
    assert scan.tables == 2
    for number, _, amount in TABLE[1:]:
        # Each row's number and amount on one row of the table, on both pages,
        # whatever the recogniser made of the description between them.
        row = re.compile(rf"^\| {number} \| [^|]+ \| {re.escape(amount)} \|$", re.MULTILINE)
        assert len(row.findall(scan.markdown)) == 2, number


@needs_model
def test_shaped_thai_and_a_narrow_table_read_whole() -> None:
    [image] = ocr_engine.pages(SHAPED.read_bytes())
    blocks = layout(ocr_engine.reader().read(image))
    tables = [b for b in blocks if isinstance(b, Table)]
    text = " ".join(line for b in blocks if isinstance(b, Paragraph) for line in b.lines)
    assert tables == [
        Table(
            [
                ["ลำดับ", "รายการ", "จำนวนเงิน (บาท)"],
                ["1", "เครื่องคอมพิวเตอร์", "25,000"],
                ["2", "เก้าอี้สำนักงาน", "3,500"],
                ["3", "ตู้เก็บเอกสาร", "4,200"],
            ]
        )
    ]
    for word in ("ครั้งที่", "ผู้เข้าร่วมทั้งสิ้น 12 คน", "เครื่อง", "ผู้ใหญ่", "น้ำ", "กุ้ง"):
        assert word in text, word


@needs_model
def test_a_blank_page_reads_as_nothing() -> None:
    blank = np.full((800, 600, 3), 255, dtype=np.uint8)
    assert ocr_engine.reader().read(blank).rows == []
