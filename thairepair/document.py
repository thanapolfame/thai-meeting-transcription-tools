"""Turn the lines read off a page into Markdown: paragraphs, and tables.

Pure text and arithmetic, no NumPy, like :mod:`thairepair.transcript`: the CLI,
the GUI and the tests all render through here, so the ``.md`` they produce is
the same, and the ``.docx`` is this Markdown sent through pandoc.

The OCR model reads text lines, not tables.  What it does report is where each
line sits, and the engine (:mod:`thairepair.ocr_engine`) has already grouped
the lines into rows, left to right, in reading order.  A table is recognised
here from that geometry alone:

1. **Cells.**  Pieces of a row separated by at least :data:`CELL_GAP` line
   heights are separate cells; closer pieces are one cell.  The engine has
   already cut lines at gaps that wide, so prose stays one cell per line.
2. **A run.**  Consecutive rows of two cells or more, at least
   :data:`MIN_TABLE_ROWS` of them, moving down the page.  One- or two-row
   interruptions with a single cell (a wrapped cell, a merged label) stay in the
   run when more table rows follow.
3. **Columns.**  The x bands that no cell crosses, measured over the rows with
   the run's usual number of cells or more.  Measured that way, a header cell
   spanning two columns does not merge them.  A run with fewer than two columns
   is not a table.
4. **Cells to columns** by their left edge.  Two cells in one column join with
   a space; a column a row leaves empty is an empty cell.

What this cannot know: merged cells (a spanning cell lands in its first
column), and a cell that wraps onto a second line, which becomes a row of its
own.  Both lose layout, never text.  Rows with too few cells to be a table are
kept as lines of text, so nothing the model read is dropped here.

Thai text normalisation lives here too, because it is string work that the
tests can reach without the model: :func:`canonical` and :func:`fix_scripts`
are ports of the model authors' own clean-up, applied to every line.
"""

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from typing import NamedTuple

from .transcript import escape

# --- Thai text --------------------------------------------------------------

#: Legacy Thai glyph-variant code points (the shifted marks of old fonts, common
#: in PDF text layers) mapped back to standard Thai, plus invisible characters
#: dropped and NBSP made a space.
_PUA: dict[int, int] = {
    0xF700: 0x0E10, 0xF701: 0x0E34, 0xF702: 0x0E35, 0xF703: 0x0E36, 0xF704: 0x0E37,
    0xF705: 0x0E48, 0xF706: 0x0E49, 0xF707: 0x0E4A, 0xF708: 0x0E4B, 0xF709: 0x0E4C,
    0xF70A: 0x0E48, 0xF70B: 0x0E49, 0xF70C: 0x0E4A, 0xF70D: 0x0E4B, 0xF70E: 0x0E4C,
    0xF70F: 0x0E0D, 0xF710: 0x0E31, 0xF711: 0x0E4D, 0xF712: 0x0E47, 0xF713: 0x0E48,
    0xF714: 0x0E49, 0xF715: 0x0E4A, 0xF716: 0x0E4B, 0xF717: 0x0E4C, 0xF718: 0x0E38,
    0xF719: 0x0E39, 0xF71A: 0x0E3A,
}  # fmt: skip
_TRANSLATE: dict[int, int | None] = {
    **_PUA,
    **dict.fromkeys(map(ord, "​‌‍⁠­﻿")),
    0x00A0: 0x20,
}

_VOWEL_MARKS = frozenset("ัิีึืฺุู็")
_TONE_MARKS = frozenset("่้๊๋์๎")
_NIKHAHIT = "ํ"
_MARK_RUN = re.compile(
    "[" + "".join(sorted(_VOWEL_MARKS | _TONE_MARKS | {_NIKHAHIT})) + "]{2,}"
)
_SARA_AM = re.compile("([่-๋]?)ํ([่-๋]?)า")
_SPACES = re.compile(r"[ \t\f\v]+")

#: A lone Latin W glued to Thai letters is พ in a loopless bold face ("W.ศ."),
#: and a Latin O or Arabic 0 among Thai digits is ๐.  Neither occurs in real
#: Thai, so the recogniser's look-alike confusion can be undone without context.
_LONE_W = re.compile(r"(?<![A-Za-z])[Ww](?=\.?[ก-ฮเ-ไ])")
_ZERO_IN_THAI = re.compile(r"(?<=[๐-๙])[Oo0]|[Oo0](?=[๐-๙])")

#: An amount whose last comma has exactly two digits after it ("88,226,21") is
#: a decimal comma the page meant as a point.
_DECIMAL_COMMA = re.compile(r"(?<![\d.,])(\d{1,3}(?:,\d{3})*),(\d{2})(?![\d.,])")


def _mark_order(match: re.Match[str]) -> str:
    """A run of marks in one order — vowel, then tone, then nikhahit — deduplicated."""
    run: str = match.group(0)

    def rank(ch: str) -> int:
        return 0 if ch in _VOWEL_MARKS else 1 if ch in _TONE_MARKS else 2

    out: list[str] = []
    for ch in sorted(run, key=rank):
        if not out or out[-1] != ch:
            out.append(ch)
    return "".join(out)


def _sara_am(match: re.Match[str]) -> str:
    before: str = match.group(1)
    after: str = match.group(2)
    return before + after + "ำ"


def canonical(text: str) -> str:
    """One spelling for each Thai rendering: NFC, marks in order, ำ composed.

    Never NFKC, which decomposes ำ.  Thai digits stay Thai digits: they are
    what the page shows.
    """
    text = unicodedata.normalize("NFC", text.translate(_TRANSLATE))
    text = _MARK_RUN.sub(_mark_order, text)
    text = _SARA_AM.sub(_sara_am, text)
    text = text.replace("เเ", "แ").replace("ำำ", "ำ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(_SPACES.sub(" ", line).strip() for line in text.split("\n")).strip()


def fix_scripts(text: str) -> str:
    """Undo the look-alike confusions described at :data:`_LONE_W`."""
    text = _LONE_W.sub("พ", text)
    return _ZERO_IN_THAI.sub("๐", text)


def clean(text: str) -> str:
    """Everything a recognised line goes through before it is laid out."""
    return _DECIMAL_COMMA.sub(r"\1.\2", fix_scripts(canonical(text)))


# --- layout -----------------------------------------------------------------

#: Pieces of a row at least this many line heights apart are separate cells.
CELL_GAP = 1.0

#: A paragraph break: a vertical gap between rows larger than this many line
#: heights, or reading moving back up the page (the next column).
PARAGRAPH_GAP = 0.8

#: A table needs at least this many rows that have two cells or more.
MIN_TABLE_ROWS = 2

#: Rows of one cell that a run may pass over when more table rows follow.
MAX_TABLE_INTERRUPTION = 2

#: A table ends at a vertical gap between rows over this many line heights, or
#: over twice its usual row spacing, whichever is larger.  Ruled tables space
#: their rows about 0.8 line heights apart (the fixture's), so the floor sits
#: well above that.
TABLE_ROW_GAP = 1.5

#: A column gap narrower than this many line heights is not a column gap.
COLUMN_GAP = 0.3


class Piece(NamedTuple):
    """One recognised line or cell, with its extent on the (straightened) page."""

    text: str
    left: float
    right: float
    top: float
    bottom: float


class Page(NamedTuple):
    """One page as the engine read it: rows top to bottom, pieces left to right."""

    rows: list[list[Piece]]
    line_height: float


class Paragraph(NamedTuple):
    """Lines of text kept as the page broke them."""

    lines: list[str]


class Table(NamedTuple):
    """Rows of cells, every row as wide as the widest."""

    rows: list[list[str]]


type Block = Paragraph | Table


def _join(left: str, right: str) -> str:
    return f"{left} {right}" if left and right else left or right


def cells(row: Sequence[Piece], line_height: float) -> list[Piece]:
    """Merge the pieces of one row that sit closer than :data:`CELL_GAP`."""
    out: list[Piece] = []
    for piece in sorted(row, key=lambda p: p.left):
        if out and piece.left - out[-1].right < CELL_GAP * line_height:
            last = out[-1]
            out[-1] = Piece(
                _join(last.text, piece.text),
                min(last.left, piece.left),
                max(last.right, piece.right),
                min(last.top, piece.top),
                max(last.bottom, piece.bottom),
            )
        else:
            out.append(piece)
    return out


def _top(row: Sequence[Piece]) -> float:
    return min(p.top for p in row)


def _bottom(row: Sequence[Piece]) -> float:
    return max(p.bottom for p in row)


def _moves_up(previous: Sequence[Piece], row: Sequence[Piece], line_height: float) -> bool:
    """Reading jumped back up the page: the start of the next column or block."""
    return _top(row) < _top(previous) - 0.5 * line_height


def _table_end(rows: Sequence[list[Piece]], start: int, line_height: float) -> int:
    """One past the last row of a table run starting at ``start``, or ``start``.

    Two guards keep running text out of a run.  A one-cell row may only
    interrupt it when it is narrower than half the table, as a wrapped cell
    is; a full-width line (a caption, a "รวม" line between two tables) is not
    a cell.  And the run ends at a vertical gap well beyond its own row
    spacing, which is where a table stops and the next thing on the page
    begins.
    """
    if len(rows[start]) < 2:
        return start
    last = start
    found = 1
    interruption = 0
    left = min(p.left for p in rows[start])
    right = max(p.right for p in rows[start])
    spacing: list[float] = []
    for k in range(start + 1, len(rows)):
        row, above = rows[k], rows[k - 1]
        if _moves_up(above, row, line_height):
            break
        gap = _top(row) - _bottom(above)
        usual = sorted(spacing)[len(spacing) // 2] if spacing else 0.0
        if gap > max(TABLE_ROW_GAP * line_height, 2 * usual):
            break
        if len(row) >= 2:
            last, found, interruption = k, found + 1, 0
            left = min(left, *(p.left for p in row))
            right = max(right, *(p.right for p in row))
        else:
            interruption += 1
            width = row[0].right - row[0].left
            if interruption > MAX_TABLE_INTERRUPTION or width >= 0.5 * (right - left):
                break
        spacing.append(max(gap, 0.0))
    return last + 1 if found >= MIN_TABLE_ROWS else start


def columns(rows: Sequence[list[Piece]], line_height: float) -> list[float]:
    """The x positions between columns: the middles of bands no cell crosses.

    Only rows with the run's usual number of cells, or more, are measured, so
    a header cell spanning two columns does not merge them.
    """
    counts = Counter(len(row) for row in rows if len(row) >= 2)
    if not counts:
        return []
    usual = max(counts.items(), key=lambda item: (item[1], item[0]))[0]
    spans = sorted(
        (piece.left, piece.right) for row in rows if len(row) >= usual for piece in row
    )
    separators: list[float] = []
    reach = spans[0][1]
    for left, right in spans[1:]:
        if left - reach >= COLUMN_GAP * line_height:
            separators.append((reach + left) / 2)
        reach = max(reach, right)
    return separators


def table(rows: Sequence[Sequence[Piece]], separators: Sequence[float]) -> Table:
    """Lay ``rows`` out in the columns ``separators`` divide them into.

    :func:`layout` passes the pieces as read, not the merged cells: a narrow
    table can set two cells closer than :data:`CELL_GAP` ("เครื่องคอมพิวเตอร์"
    and "25,000"), and the separators found from the other rows are what
    tell them apart.  In the rows the separators come from, no separator
    falls inside a cell, so those rows lay out as their cells did.
    """
    width = len(separators) + 1
    out: list[list[str]] = []
    for row in rows:
        line = [""] * width
        for piece in row:
            column = sum(1 for x in separators if piece.left >= x)
            line[column] = _join(line[column], piece.text)
        out.append(line)
    return Table(out)


def layout(page: Page) -> list[Block]:
    """The page as paragraphs and tables, in reading order."""
    height = max(page.line_height, 1.0)
    read = [row for row in page.rows if row]
    rows = [cells(row, height) for row in read]
    blocks: list[Block] = []
    lines: list[str] = []
    previous: list[Piece] | None = None

    def flush() -> None:
        if lines:
            blocks.append(Paragraph(list(lines)))
            lines.clear()

    i = 0
    while i < len(rows):
        end = _table_end(rows, i, height)
        if end > i:
            separators = columns(rows[i:end], height)
            if separators:
                flush()
                blocks.append(table(read[i:end], separators))
                previous = rows[end - 1]
                i = end
                continue
        row = rows[i]
        if previous is not None and (
            _moves_up(previous, row, height)
            or _top(row) - _bottom(previous) > PARAGRAPH_GAP * height
        ):
            flush()
        lines.append(" ".join(piece.text for piece in row))
        previous = row
        i += 1
    flush()
    return blocks


# --- Markdown ---------------------------------------------------------------

#: What would start a list, a heading underline or a thematic break at the
#: beginning of a line.  OCR text is literal, so each is escaped.
_LINE_START = re.compile(r"^(\d{1,9})([.)])|^([-+=])")


def _literal(text: str) -> str:
    """``escape`` plus the Markdown that only means something at a line's start."""
    escaped = escape(text)
    return _LINE_START.sub(
        lambda m: f"{m.group(1)}\\{m.group(2)}" if m.group(1) else f"\\{m.group(3)}",
        escaped,
    )


def _markdown_table(block: Table) -> list[str]:
    def line(row: Sequence[str]) -> str:
        return "| " + " | ".join(escape(cell) for cell in row) + " |"

    header, *body = block.rows
    return [line(header), "|" + " --- |" * len(header), *(line(row) for row in body), ""]


def _markdown_paragraph(block: Paragraph) -> list[str]:
    # A backslash at a line's end is a hard break, so each line of the page
    # stays a line in the .md and in Word, rather than reflowing.  Thai wraps
    # between words without a space, so reflowing would glue words together.
    text = [_literal(line) for line in block.lines]
    return [line + "\\" for line in text[:-1]] + text[-1:] + [""]


def render_markdown(
    pages: Sequence[list[Block]],
    *,
    source: str,
    model: str,
    when: datetime,
) -> str:
    """The whole document: a title, a details table, a caveat, the pages."""
    stem = source.rpartition(".")[0] or source
    lines: list[str] = [
        f"# {escape(stem)}",
        "",
        "| | |",
        "| --- | --- |",
        f"| ไฟล์ต้นฉบับ | {escape(source)} |",
        f"| จำนวนหน้า | {len(pages)} |",
        f"| อ่านเมื่อ | {when:%Y-%m-%d %H:%M} |",
        f"| โมเดล | {escape(model)} |",
        "",
        "> อ่านข้อความอัตโนมัติด้วยคอมพิวเตอร์ในเครื่อง ตารางจัดจากตำแหน่งของข้อความ "
        "ควรตรวจทานกับต้นฉบับก่อนนำไปใช้ · "
        "machine OCR, tables rebuilt from layout; check against the original before use.",
        "",
    ]
    for number, blocks in enumerate(pages, start=1):
        lines += [f"## หน้า {number}" if len(pages) > 1 else "## ข้อความ", ""]
        if not blocks:
            lines += ["*ไม่พบข้อความในหน้านี้ · no text was found on this page.*", ""]
        for block in blocks:
            if isinstance(block, Table):
                lines += _markdown_table(block)
            else:
                lines += _markdown_paragraph(block)
    return "\n".join(lines)
