"""Thai document OCR, offline and on the CPU, with OpenThai2.2 OCR Text.

This is the engine behind the document tab and ``ocr.py``.  It imports NumPy
and OpenCV at the top, so nothing reaches it until :func:`thairepair.ocr.ready`
has said the packages and the model are in place.  The repair path never
imports it.

The pipeline is a typed port of ``runtime/line_engine.py`` from the model's
repository (Apache-2.0), for the same two reasons :mod:`thairepair.speech` is a
port: that file is code fetched from the internet, and the type gate would
never see it.  Per page:

    image -> detector (probability map -> boxes, grown by DB's unclip)
          -> straighten a page tilted by 2.5 degrees or more, detect again
          -> lines cut at blank gaps (two cells the detector ran together)
          -> crops -> recogniser (48 px high, batched) -> greedy CTC
          -> a second recogniser for lines that read as Thai-Latin mixtures
          -> drop stamps, specks and fragments -> rows in reading order

The thresholds are the ones the model ships in ``det.yml`` and ``config.json``
at the pinned revision, so this reads a page as the authors' runtime does up to
what the port leaves out: turning sideways and upside-down pages, re-attaching
floating tone marks of old letterpress, the ๙ classifier, flattening phone
photos, and the banded column split.  Those make old books and photos read
worse here than in the reference; scans and PDFs, which this tab is for, take
none of those paths.  Two leave a mark on ordinary documents.  A page scanned
sideways or upside down (a wide table printed landscape) is read as it lies,
which is badly, so it must be turned first.  And a two-column page whose
columns meet a full-width title with no blank gap between them is read
straight across both columns.

ONNX Runtime and pypdfium2 ship without type information.  They are loaded with
:func:`importlib.import_module`, and what they return is pinned through
``np.asarray`` into an annotated local.  OpenCV is typed and imported normally.
"""

import importlib
import math
import os
import re
import threading
import time
from collections.abc import Iterator, Sequence
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
import numpy.typing as npt

from . import ocr
from .document import Block, Page, Piece, Table, clean, layout, render_markdown

#: A BGR page, 8 bits a channel, as OpenCV holds images.
type Image = npt.NDArray[np.uint8]

#: A text box: four corners, top-left, top-right, bottom-right, bottom-left.
type Box = npt.NDArray[np.float32]

type Floats = npt.NDArray[np.float32]

#: How the document names the model, revision included.
MODEL_LABEL = f"{ocr.MODEL_NAME} ({ocr.REPO}@{ocr.REVISION[:7]})"

# Detection, from det.yml (thresh, box_thresh, unclip_ratio) and the runtime's
# defaults.  ``LIMIT`` is the long side the page is scaled to for the detector.
DET_LIMIT = 1280.0
DET_THRESH = 0.2
DET_BOX_THRESH = 0.4
DET_UNCLIP = 1.4
DET_MIN_SIZE = 3.0
DET_MAX_CANDIDATES = 3000
DET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
DET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

#: A line is cut where it has a blank stretch this many line heights wide.
SPLIT_GAP = 1.2

#: A page whose lines lean more than this, in degrees, is straightened.
DESKEW_ABOVE = 2.5

# Recognition, from config.json.
REC_HEIGHT = 48
REC_MAX_WIDTH = 3200
REC_BATCH = 16
#: No crop is padded to more than this many times its own width; see _batches.
REC_PAD_LIMIT = 2.0
DROP_BELOW = 0.8
JUNK_BELOW = 0.9
JUNK_INVALID = 0.05
MIN_CHARS = 2
MIN_CHARS_DIGITS = 1
MIN_CHARS_DIGITS_HEIGHT = 0.62

#: PDF pages are rendered at this resolution: 12 pt text comes out about 40 px
#: high, just under the 48 px the recogniser reads at.
PDF_DPI = 250

#: A poster-sized PDF page is rendered smaller than :data:`PDF_DPI` so that it
#: stays under this many pixels.
MAX_PAGE_PIXELS = 40_000_000

#: pdfium is not thread-safe, and the server answers requests on threads.
_PDFIUM = threading.Lock()

_DIGITS = frozenset("0123456789๐๑๒๓๔๕๖๗๘๙")
_LATIN = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")
_MARKS = frozenset(
    "ัิีึืฺุู็่้๊๋์ํ๎"
)
_LEADING = frozenset("เแโใไ")


# --- geometry ---------------------------------------------------------------


class Extent(NamedTuple):
    """A box's bounds in the straightened frame the rows are built in."""

    left: float
    right: float
    top: float
    bottom: float


def order_points(points: npt.NDArray[np.float32]) -> Box:
    """Four points -> top-left, top-right, bottom-right, bottom-left."""
    by_x = points[np.argsort(points[:, 0])]
    left = by_x[:2][np.argsort(by_x[:2, 1])]
    right = by_x[2:][np.argsort(by_x[2:, 1])]
    return np.array([left[0], right[0], right[1], left[1]], dtype=np.float32)


def _height(box: Box) -> float:
    return float(np.linalg.norm(box[0] - box[3]))


def _width(box: Box) -> float:
    return float(np.linalg.norm(box[0] - box[1]))


def line_height(boxes: Sequence[Box]) -> float:
    """The typical text-line height: the median over line-shaped boxes.

    Line-shaped means at least twice as wide as tall.  Bold text can shed more
    fragment boxes (detached marks) than it has lines, and a median over every
    box would then measure the fragments.
    """
    heights = [max(_height(b), 1.0) for b in boxes]
    if not heights:
        return 1.0
    lines = [h for b, h in zip(boxes, heights) if _width(b) >= 2 * h]
    return float(np.median(lines if len(lines) >= 3 else heights))


def page_skew(boxes: Sequence[Box]) -> float:
    """Median text-line angle in degrees, from boxes at least 3x wider than tall."""
    angles: list[float] = []
    for b in boxes:
        dx, dy = float(b[1][0] - b[0][0]), float(b[1][1] - b[0][1])
        if math.hypot(dx, dy) >= 3 * max(_height(b), 1.0):
            angles.append(math.degrees(math.atan2(dy, dx)))
    return float(np.median(angles)) if angles else 0.0


def extents(boxes: Sequence[Box], angle: float) -> list[Extent]:
    """Each box's bounds once the page is turned by ``-angle`` degrees.

    On a page scanned 1 degree off, a table row's cells sit 20 px apart in y
    across an A4 width, enough for plain y-grouping to move a number to the
    next row.  Rows are grouped in this straightened frame instead.
    """
    a = math.radians(-angle)
    turn = np.array(
        [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]], dtype=np.float32
    )
    out: list[Extent] = []
    for b in boxes:
        p = b.astype(np.float32) @ turn.T
        out.append(
            Extent(
                float(p[:, 0].min()), float(p[:, 0].max()),
                float(p[:, 1].min()), float(p[:, 1].max()),
            )
        )  # fmt: skip
    return out


def crop_line(image: Image, box: Box) -> Image:
    """Perspective-rectify one quadrilateral into an upright line image."""
    width = max(int(max(_width(box), float(np.linalg.norm(box[3] - box[2])))), 1)
    height = max(int(max(_height(box), float(np.linalg.norm(box[1] - box[2])))), 1)
    target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(box.astype(np.float32), target)
    out = cv2.warpPerspective(
        image, matrix, (width, height),
        borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC,
    )  # fmt: skip
    return np.asarray(out, dtype=np.uint8)


def flatten(gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Dark text on white from any line crop, whatever its colours.

    Each column's background is the median of the crop's top and bottom
    margins, smoothed along the line, and text is whatever differs from it,
    light or dark.  The recogniser was trained on grey lines only; coloured
    and light-on-dark text reads as garbage without this.
    """
    h = gray.shape[0]
    k = max(2, h // 6)
    margins = np.concatenate([gray[:k], gray[-k:]], axis=0)
    background = np.asarray(np.median(margins, axis=0), dtype=np.uint8)
    window = max(3, min(h | 1, 255))
    strip = np.ascontiguousarray(np.repeat(background[None, :], 3, axis=0))
    smooth = np.asarray(cv2.medianBlur(strip, window)[1], dtype=np.float32)
    diff = np.abs(gray.astype(np.float32) - smooth[None, :])
    histogram = np.cumsum(np.bincount(diff.astype(np.uint8).ravel(), minlength=256))
    high = max(float(np.searchsorted(histogram, 0.98 * histogram[-1])), 24.0)
    return np.asarray(255 - np.clip(diff * (255.0 / high), 0, 255), dtype=np.uint8)


def _gray(image: Image) -> npt.NDArray[np.uint8]:
    return np.asarray(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), dtype=np.uint8)


def split_line(image: Image, box: Box, ratio: float = SPLIT_GAP) -> list[Box]:
    """One line box -> its pieces between blank stretches >= ``ratio`` heights.

    The detector can run one box across two table cells, or across a column
    gutter to the next column's first letter.  Cutting there is what keeps a
    table's cells apart for :mod:`thairepair.document` to find.
    """
    crop = crop_line(image, box)
    h, w = crop.shape[:2]
    if w < 4 * h or h < 4:
        return [box]
    ink = (flatten(_gray(crop)) < 128).any(axis=0)
    segments: list[tuple[int, int]] = []
    start: int | None = None
    blank = 0
    for x, on in enumerate(ink.tolist()):
        if on:
            if start is None:
                start = x
            elif blank >= ratio * h:
                segments.append((start, x - blank))
                start = x
            blank = 0
        elif start is not None:
            blank += 1
    if start is not None:
        segments.append((start, w - blank))
    if not segments or (
        len(segments) == 1 and segments[0][0] < ratio * h and w - segments[0][1] < ratio * h
    ):
        return [box]
    top, bottom = box[1] - box[0], box[2] - box[3]
    pad = 0.15 * h
    out: list[Box] = []
    for x0, x1 in segments:
        t0, t1 = max(0.0, (x0 - pad) / w), min(1.0, (x1 + pad) / w)
        out.append(
            np.array(
                [box[0] + t0 * top, box[0] + t1 * top, box[3] + t1 * bottom, box[3] + t0 * bottom],
                dtype=np.float32,
            )
        )
    return out


def deskew(image: Image, angle: float) -> Image:
    """Rotate so lines leaning by ``angle`` degrees run level.

    The canvas grows to fit, and the new area takes the page's own border
    colour, so the detector sees no edge where there was none.
    """
    h, w = image.shape[:2]
    matrix = np.asarray(cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), dtype=np.float64)
    cos, sin = abs(float(matrix[0, 0])), abs(float(matrix[0, 1]))
    new_w, new_h = int(round(h * sin + w * cos)), int(round(h * cos + w * sin))
    matrix[0, 2] += new_w / 2 - w / 2
    matrix[1, 2] += new_h / 2 - h / 2
    edge = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]], axis=0)
    fill = tuple(int(v) for v in np.median(edge, axis=0))
    out = cv2.warpAffine(
        image, matrix, (new_w, new_h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill,
    )  # fmt: skip
    return np.asarray(out, dtype=np.uint8)


# --- reading order ----------------------------------------------------------


def _gaps(spans: list[tuple[float, float]], min_gap: float) -> list[tuple[float, float]]:
    """Empty bands between intervals, at least ``min_gap`` wide."""
    spans = sorted(spans)
    out: list[tuple[float, float]] = []
    reach = spans[0][1]
    for lo, hi in spans[1:]:
        if lo - reach >= min_gap:
            out.append((reach, lo))
        reach = max(reach, hi)
    return out


_ENUM = re.compile(r"^\s*\(?([0-9๐-๙]{1,4})\s*[.)]")
_DIGIT_RUN = re.compile(r"[0-9๐-๙]+")


def _enum(text: str) -> int | None:
    match = _ENUM.match(text)
    if match is None:
        return None
    digits: str = match.group(1)
    return int(digits.translate(str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")))


def _middle(e: Extent) -> float:
    return (e.top + e.bottom) / 2


def _next_to(side: list[int], ext: Sequence[Extent], hmed: float, gutter_on_right: bool) -> list[int]:
    """The column of ``side`` that touches the gutter (a side can hold several)."""
    if not side:
        return side
    gaps = _gaps([(ext[i].left, ext[i].right) for i in side], 0.8 * hmed)
    if not gaps:
        return side
    if gutter_on_right:
        return [i for i in side if ext[i].left >= gaps[-1][1]]
    return [i for i in side if ext[i].right <= gaps[0][0]]


def _prose(column: list[int], ext: Sequence[Extent], hmed: float, texts: Sequence[str]) -> bool:
    """Whether ``column`` is a column of running text, which a gutter may split.

    Tables and grids fail it: few lines, ragged short labels, digit amounts, or
    one value repeated down the column.  They stay in row order, each amount
    next to its label.
    """
    if len(column) < 12:
        return False
    widths = [ext[i].right - ext[i].left for i in column]
    span = max(ext[i].right for i in column) - min(ext[i].left for i in column)
    if float(np.median(widths)) < 7 * hmed or sum(w >= 0.75 * span for w in widths) < 0.35 * len(widths):
        return False
    chars = [c for i in column for c in texts[i] if not c.isspace()]
    if chars and sum(c in _DIGITS for c in chars) > 0.3 * len(chars):
        return False
    return len({texts[i].strip() for i in column}) >= 0.8 * len(column)


def _numbered_across(
    left: list[int], right: list[int], ext: Sequence[Extent], hmed: float, texts: Sequence[str]
) -> bool:
    """Most facing lines numbered n (left) and n+1 (right): a list read across."""
    pairs = 0
    for i in left:
        a = _enum(texts[i])
        if a is None:
            continue
        if any(
            _enum(texts[j]) == a + 1 and abs(_middle(ext[j]) - _middle(ext[i])) <= 0.5 * hmed
            for j in right
        ):
            pairs += 1
    return pairs >= 0.5 * min(len(left), len(right))


def _start_repeat(lines: list[str]) -> float:
    """Share of lines starting (first 3 characters) like one of the 2 commonest starts."""
    starts = [_DIGIT_RUN.sub("D", x.strip())[:3] for x in lines if x.strip()]
    if not starts:
        return 0.0
    counts: dict[str, int] = {}
    for s in starts:
        counts[s] = counts.get(s, 0) + 1
    return sum(sorted(counts.values(), reverse=True)[:2]) / len(starts)


def _list_pair(left: list[int], right: list[int], texts: Sequence[str]) -> bool:
    """Two sides of a gap that start their lines alike: the columns of a list.

    "นาย…/นาง…" beside "กรรมการ…" is a name and a position, read row by row;
    prose columns start their lines on any word.
    """
    if not left or not right:
        return False
    shares = [_start_repeat([texts[i] for i in side]) for side in (left, right)]
    return sum(shares) / 2 >= 0.6


def blocks(
    idx: list[int], ext: Sequence[Extent], hmed: float, texts: Sequence[str], depth: int = 0
) -> list[list[int]]:
    """A recursive XY-cut into blocks read one after another.

    A vertical cut is taken only between two columns of prose; otherwise the
    widest horizontal gap of 0.8 line heights splits top from bottom.
    """
    if len(idx) < 6 or depth > 12:
        return [idx]
    cuts: list[tuple[float, list[int], list[int]]] = []
    for g0, g1 in _gaps([(ext[i].left, ext[i].right) for i in idx], 0.8 * hmed):
        left = [i for i in idx if ext[i].right <= g0]
        right = [i for i in idx if ext[i].left >= g1]
        lcol, rcol = _next_to(left, ext, hmed, True), _next_to(right, ext, hmed, False)
        if (
            _prose(lcol, ext, hmed, texts)
            and _prose(rcol, ext, hmed, texts)
            and not _numbered_across(lcol, rcol, ext, hmed, texts)
            and not _list_pair(lcol, rcol, texts)
        ):
            cuts.append((g1 - g0, left, right))
    if cuts:
        _, left, right = max(cuts, key=lambda c: c[0])
        return blocks(left, ext, hmed, texts, depth + 1) + blocks(right, ext, hmed, texts, depth + 1)
    horizontal = _gaps([(ext[i].top, ext[i].bottom) for i in idx], 0.8 * hmed)
    if not horizontal:
        return [idx]
    g0, g1 = max(horizontal, key=lambda g: g[1] - g[0])
    top = [i for i in idx if ext[i].bottom <= g0]
    bottom = [i for i in idx if ext[i].top >= g1]
    return blocks(top, ext, hmed, texts, depth + 1) + blocks(bottom, ext, hmed, texts, depth + 1)


def reading_order(
    boxes: Sequence[Box], ext: Sequence[Extent], texts: Sequence[str]
) -> list[list[int]]:
    """Rows top to bottom, each left to right, block by block.

    Rows are built from full-height lines only; small boxes (detached marks, a
    stray symbol) join the nearest row afterwards without moving it, so a
    chain of marks cannot merge two lines into one row.
    """
    if not boxes:
        return []
    hmed = line_height(boxes)
    flat = [
        Extent(float(b[:, 0].min()), float(b[:, 0].max()), float(b[:, 1].min()), float(b[:, 1].max()))
        for b in boxes
    ]
    idx = list(range(len(boxes)))
    found = blocks(idx, ext, hmed, texts)
    # The skew is a median over line tops, which can be a degree or two off on
    # a straight page; turned by it, a narrow gutter is covered by line ends.
    # The unturned frame wins when it finds more blocks.
    alternative = blocks(idx, flat, hmed, texts)
    if len(alternative) > len(found):
        found = alternative

    heights = [max(_height(b), 1.0) for b in boxes]
    tolerance = 0.5 * hmed
    rows: list[list[int]] = []
    for block in found:
        full = [i for i in block if heights[i] >= 0.6 * hmed] or list(block)
        small = [i for i in block if i not in set(full)]
        grouped: list[list[int]] = []
        for i in sorted(full, key=lambda k: _middle(ext[k])):
            if grouped and abs(_middle(ext[i]) - float(np.mean([_middle(ext[j]) for j in grouped[-1]]))) <= tolerance:
                grouped[-1].append(i)
            else:
                grouped.append([i])
        centres = [float(np.mean([_middle(ext[j]) for j in row])) for row in grouped]
        for i in small:
            distance = [abs(_middle(ext[i]) - c) for c in centres]
            if distance and min(distance) <= tolerance + 0.5 * heights[i]:
                grouped[int(np.argmin(distance))].append(i)
            else:
                grouped.append([i])
                centres.append(_middle(ext[i]))
        for r in sorted(range(len(grouped)), key=lambda r: centres[r]):
            rows.append(sorted(grouped[r], key=lambda k: (ext[k].left + ext[k].right) / 2))
    return rows


# --- the line filter --------------------------------------------------------


def _is_consonant(ch: str) -> bool:
    return "ก" <= ch <= "ฮ"


def invalid_share(text: str) -> float:
    """Share of Thai characters that break Thai spelling.

    A mark with no consonant under it, or a leading vowel not followed by a
    consonant.  Stamps, seals and signatures read as strings that score high;
    real text in an unfamiliar font scores near zero.
    """
    thai = bad = 0
    for i, ch in enumerate(text):
        if not "฀" <= ch <= "๿":
            continue
        thai += 1
        prev = text[i - 1] if i else " "
        if ch in _MARKS and not (
            _is_consonant(prev) or (prev in _MARKS and i >= 2 and _is_consonant(text[i - 2]))
        ):
            bad += 1
        elif ch in _LEADING and not (i + 1 < len(text) and _is_consonant(text[i + 1])):
            bad += 1
    return bad / thai if thai else 0.0


def drop_reason(text: str, confidence: float, height_ratio: float) -> str | None:
    """Why the line filter drops a cleaned reading, or ``None`` to keep it.

    ``height_ratio`` is the box's height over the page's line height: a lone
    digit or Latin letter is a table cell ("2") when it stands as tall as the
    text, and a speck or an ornament when it does not.
    """
    if not text:
        return "empty"
    if confidence < DROP_BELOW:
        return "low_confidence"
    bare = text.replace(" ", "")
    shortest = MIN_CHARS
    if bare and all(ch in _DIGITS or ch in _LATIN for ch in bare) and (
        height_ratio >= MIN_CHARS_DIGITS_HEIGHT
    ):
        shortest = MIN_CHARS_DIGITS
    if len(bare) < shortest:
        return "too_short"
    if confidence < JUNK_BELOW and invalid_share(text) > JUNK_INVALID:
        return "invalid_thai"
    return None


def fragments(boxes: Sequence[Box], texts: Sequence[str]) -> set[int]:
    """Boxes that are pieces of a neighbouring line: a stacked mark, a tail.

    At most 3 characters, under 35% of the line height, and touching a
    full-height line above or below.  Read alone they come out as junk.
    """
    if len(boxes) < 3:
        return set()
    heights = [_height(b) for b in boxes]
    hmed = line_height(boxes)
    out: set[int] = set()
    for i, b in enumerate(boxes):
        if heights[i] >= 0.35 * hmed or len(texts[i].replace(" ", "")) > 3:
            continue
        x0, x1 = float(b[:, 0].min()), float(b[:, 0].max())
        y0, y1 = float(b[:, 1].min()), float(b[:, 1].max())
        for j, c in enumerate(boxes):
            if j == i or heights[j] < 0.6 * hmed:
                continue
            if (
                float(c[:, 0].min()) <= x1
                and x0 <= float(c[:, 0].max())
                and min(abs(y0 - float(c[:, 1].max())), abs(float(c[:, 1].min()) - y1)) <= 0.5 * hmed
            ):
                out.add(i)
                break
    return out


def mixed(text: str) -> int:
    """Latin letters inside words that also hold Thai: "lละพลNSะทU" -> 4.

    The first recogniser reads loopless Thai faces (Kanit, Prompt) as Latin
    look-alikes inside Thai words; a Thai word beside an English one does not
    count.
    """
    n = 0
    for token in text.split():
        if any("ก" <= ch <= "๎" for ch in token):
            n += sum(1 for ch in token if ch in _LATIN)
    return n


# --- the model --------------------------------------------------------------


class Reading(NamedTuple):
    """What the recogniser made of one crop."""

    text: str
    confidence: float


def _batches(ratios: Sequence[float]) -> list[list[int]]:
    """Crop indices grouped for the recogniser, narrowest first.

    A batch is padded to its widest crop, and the padding is not neutral: a
    lone table number ("1", "3") batched with full text lines, and so read
    as one character followed by a line's width of grey, came back as "$"
    and "๒s" at low confidence, and was dropped.  Read alone each reads right
    at 0.999.  So a batch closes before any crop in it would be padded to
    more than :data:`REC_PAD_LIMIT` times its own width, as well as at
    :data:`REC_BATCH` crops.  There is no floor under a crop's width: a
    table "1" is narrower than it is tall, and padded to a square's width
    twice over it read at 0.67 and was dropped again.
    """
    out: list[list[int]] = []
    for i in sorted(range(len(ratios)), key=lambda k: ratios[k]):
        if (
            out
            and len(out[-1]) < REC_BATCH
            and ratios[i] <= REC_PAD_LIMIT * ratios[out[-1][0]]
        ):
            out[-1].append(i)
        else:
            out.append([i])
    return out


class _Session:
    """One ONNX graph on the CPU; :meth:`run` returns its first output."""

    def __init__(self, path: Path, threads: int) -> None:
        ort = importlib.import_module("onnxruntime")
        options = ort.SessionOptions()
        options.log_severity_level = 3  # paddle2onnx exports warn by the dozen
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        # Every page size is a new input shape, and ONNX Runtime's cached
        # memory patterns grow without bound across them (to ~3 GB on macOS).
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        # CPU explicitly, as for speech: a GPU build must behave the same.
        self._session: Any = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input: str = str(self._session.get_inputs()[0].name)

    def run(self, x: Floats) -> Floats:
        outputs: list[Any] = self._session.run(None, {self._input: x})
        return np.asarray(outputs[0], dtype=np.float32)


class LineReader:
    """The detector and both recognisers, shared by every request."""

    def __init__(self, folder: Path, threads: int) -> None:
        self.detector = _Session(folder / "det.onnx", threads)
        self.recogniser = _Session(folder / "rec.onnx", threads)
        self.recogniser2 = _Session(folder / "rec2.onnx", threads)
        listed = (folder / "rec_dict.txt").read_text(encoding="utf-8").split("\n")
        # CTC classes: 0 is the blank, then the list, then the space PaddleOCR
        # appends to it.
        self.alphabet: list[str] = ["", *(c for c in listed if c), " "]

    # -- detection ------------------------------------------------------------

    def detect(self, image: Image) -> list[Box]:
        """Every text line on the page, as a box in the page's pixels."""
        h0, w0 = image.shape[:2]
        # A white border so text touching the edge still closes a region.
        pad = max(8, int(0.05 * min(h0, w0)))
        padded = np.asarray(
            cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(255, 255, 255)),
            dtype=np.uint8,
        )
        h, w = padded.shape[:2]
        # The long side to the detector's size in both directions: a small
        # crop of one word is otherwise too small for it to find anything.
        scale = min(DET_LIMIT / max(h, w), 4.0)
        rh = max(32, int(round(h * scale / 32)) * 32)
        rw = max(32, int(round(w * scale / 32)) * 32)
        resized = np.asarray(cv2.resize(padded, (rw, rh)), dtype=np.float32) / 255.0
        x = np.ascontiguousarray(((resized - DET_MEAN) / DET_STD).transpose(2, 0, 1)[None])
        probability: Floats = self.detector.run(x.astype(np.float32))[0, 0]

        bitmap = (probability > DET_THRESH).astype(np.uint8)
        contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        sx, sy = w / probability.shape[1], h / probability.shape[0]
        boxes: list[Box] = []
        for contour in list(contours)[:DET_MAX_CANDIDATES]:
            (cx, cy), (bw, bh), angle = cv2.minAreaRect(contour)
            if min(bw, bh) < DET_MIN_SIZE:
                continue
            core = order_points(np.asarray(cv2.boxPoints(((cx, cy), (bw, bh), angle)), dtype=np.float32))
            if _box_score(probability, core) < DET_BOX_THRESH:
                continue
            # DB's unclip: the shrunk text kernel grown by area * ratio /
            # perimeter on every side.  The kernel is a rectangle here, and a
            # rectangle offset with round joins has the rectangle grown by the
            # same distance as its minimum-area box, so this is the reference's
            # polygon offset without the polygon library.
            grow = bw * bh * DET_UNCLIP / (2 * (bw + bh))
            gw, gh = bw + 2 * grow, bh + 2 * grow
            if min(gw, gh) < DET_MIN_SIZE + 2:
                continue
            box = order_points(np.asarray(cv2.boxPoints(((cx, cy), (gw, gh), angle)), dtype=np.float32))
            box[:, 0] = np.clip(box[:, 0] * sx - pad, 0, w0 - 1)
            box[:, 1] = np.clip(box[:, 1] * sy - pad, 0, h0 - 1)
            if np.ptp(box[:, 0]) >= 2 and np.ptp(box[:, 1]) >= 2:
                boxes.append(box)
        return boxes

    # -- recognition ----------------------------------------------------------

    def recognise(self, crops: Sequence[Image], second: bool = False) -> list[Reading]:
        """Read each crop, batched by width, with greedy CTC."""
        session = self.recogniser2 if second else self.recogniser
        lines: list[Image] = []
        for crop in crops:
            width = max(1, int(math.ceil(REC_HEIGHT * crop.shape[1] / max(crop.shape[0], 1))))
            small = np.asarray(cv2.resize(crop, (width, REC_HEIGHT)), dtype=np.uint8)
            flat = flatten(_gray(small))
            lines.append(np.asarray(cv2.cvtColor(flat, cv2.COLOR_GRAY2BGR), dtype=np.uint8))

        ratios = [line.shape[1] / max(line.shape[0], 1) for line in lines]
        out: list[Reading] = [Reading("", 0.0)] * len(lines)
        for chunk in _batches(ratios):
            width = min(REC_MAX_WIDTH, max(16, int(math.ceil(REC_HEIGHT * max(ratios[i] for i in chunk)))))
            # Zero is mid-grey once normalised: the padding on the right.
            batch = np.zeros((len(chunk), 3, REC_HEIGHT, width), dtype=np.float32)
            for n, i in enumerate(chunk):
                w = min(width, max(1, int(math.ceil(REC_HEIGHT * ratios[i]))))
                pixels = np.asarray(cv2.resize(lines[i], (w, REC_HEIGHT)), dtype=np.float32) / 255.0
                batch[n, :, :, :w] = ((pixels - 0.5) / 0.5).transpose(2, 0, 1)
            probabilities = session.run(batch)
            for n, i in enumerate(chunk):
                out[i] = self._ctc(probabilities[n])
        return out

    def _ctc(self, frames: Floats) -> Reading:
        """Greedy CTC: the best class per frame, repeats merged, blanks dropped."""
        ids = frames.argmax(axis=1)
        confidence = frames.max(axis=1)
        keep = np.ones(ids.shape, dtype=bool)
        keep[1:] = ids[1:] != ids[:-1]
        keep &= ids != 0
        text = "".join(
            self.alphabet[i] if i < len(self.alphabet) else "" for i in ids[keep].tolist()
        )
        return Reading(text, float(confidence[keep].mean()) if keep.any() else 0.0)

    def read_boxes(self, image: Image, boxes: Sequence[Box]) -> list[Reading]:
        """Recognise every box, turning tall ones and re-reading Thai-Latin mixtures.

        A box taller than wide is a vertical run of text (a turned table
        header) or one tall character, so it is read as cut and turned both
        ways, and the most confident reading kept.
        """
        raw = [crop_line(image, b) for b in boxes]
        tall = [n for n, c in enumerate(raw) if c.shape[0] >= 1.5 * c.shape[1]]
        turned = [np.ascontiguousarray(np.rot90(raw[n], k)) for k in (1, -1) for n in tall]
        readings = self.recognise([*raw, *turned])
        out = readings[: len(raw)]
        was_turned: set[int] = set()
        for j, n in enumerate(tall):
            for alternative in (readings[len(raw) + j], readings[len(raw) + len(tall) + j]):
                if alternative.confidence > out[n].confidence:
                    out[n] = alternative
                    was_turned.add(n)
        suspects = [n for n, r in enumerate(out) if n not in was_turned and mixed(r.text) >= 1]
        if suspects:
            again = self.recognise([raw[n] for n in suspects], second=True)
            for n, alternative in zip(suspects, again):
                if mixed(alternative.text) < mixed(out[n].text):
                    out[n] = alternative
        return out

    # -- a page ---------------------------------------------------------------

    def _split(self, image: Image, boxes: Sequence[Box]) -> tuple[list[Box], list[Reading]]:
        """Read each line, or its pieces when cutting it at gaps reads as well.

        The pieces replace the line only if every piece survives the
        confidence filter and together they keep 90% of the characters the
        whole line reads; a widely spaced header would otherwise lose its
        short pieces.
        """
        groups = [split_line(image, b) for b in boxes]
        changed = [len(g) > 1 or g[0] is not b for b, g in zip(boxes, groups)]
        pieces = [p for g in groups for p in g]
        whole = [b for b, c in zip(boxes, changed) if c]
        readings = self.read_boxes(image, [*pieces, *whole])
        final: list[Box] = []
        out: list[Reading] = []
        k, e = 0, len(pieces)
        for b, group, cut in zip(boxes, groups, changed):
            parts = readings[k : k + len(group)]
            k += len(group)
            if cut:
                alone = readings[e]
                e += 1
                kept = sum(len(r.text.replace(" ", "")) for r in parts)
                if (
                    min(r.confidence for r in parts) < DROP_BELOW
                    or kept < 0.9 * len(alone.text.replace(" ", ""))
                ):
                    final.append(b)
                    out.append(alone)
                    continue
            final += group
            out += parts
        return final, out

    def read(self, image: Image) -> Page:
        """One page, as rows of cleaned text with their positions."""
        boxes = self.detect(image)
        h, w = image.shape[:2]
        if not boxes and h <= 200 and w >= 1.5 * h:
            # A single line cut out of something: read the whole image as it.
            boxes = [np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)]
        skew = page_skew(boxes)
        if abs(skew) >= DESKEW_ABOVE:
            # Cutting each line out at an angle loses thin marks (แต่ -> ต่).
            image = deskew(image, skew)
            boxes = self.detect(image)

        boxes, readings = self._split(image, boxes)
        if not boxes:
            return Page([], 1.0)
        raw = [r.text for r in readings]
        ext = extents(boxes, page_skew(boxes))
        hmed = line_height(boxes)
        dropped = fragments(boxes, raw)
        texts = [clean(t) for t in raw]

        rows: list[list[Piece]] = []
        for row in reading_order(boxes, ext, raw):
            kept: list[Piece] = []
            for i in row:
                if i in dropped:
                    continue
                if drop_reason(texts[i], readings[i].confidence, _height(boxes[i]) / hmed):
                    continue
                e = ext[i]
                kept.append(Piece(texts[i], e.left, e.right, e.top, e.bottom))
            if kept:
                rows.append(kept)
        return Page(rows, hmed)


def _box_score(probability: Floats, box: Box) -> float:
    """The mean probability inside ``box``: how sure the detector is of it."""
    h, w = probability.shape
    x0 = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1))
    x1 = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
    y0 = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1))
    y1 = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    corners = (box - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(mask, [corners], (1,))
    return float(cv2.mean(probability[y0 : y1 + 1, x0 : x1 + 1], mask)[0])


@lru_cache(maxsize=1)
def reader() -> LineReader:
    """The one loaded model, shared by every request, like the lexicon is.

    ONNX Runtime sessions are safe to run from several threads at once, and a
    page's state lives in :meth:`LineReader.read`'s locals.
    """
    if not ocr.model_installed():
        raise ValueError(
            "ยังไม่ได้ติดตั้งโมเดล OCR — กดปุ่มติดตั้งในหน้าเว็บ หรือสั่ง ocr.py --install "
            "(the OCR model is not installed)"
        )
    return LineReader(ocr.MODEL_DIR, threads=min(8, os.cpu_count() or 1))


# --- input ------------------------------------------------------------------


def _bgr(pixels: npt.NDArray[Any]) -> Image:
    """Any decoded image -> 8-bit BGR, transparency laid on white."""
    array = np.asarray(pixels)
    if array.dtype == np.uint16:
        array = (array // 257).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array.astype(np.float64) * (255 if array.max() <= 1.0 else 1), 0, 255).astype(np.uint8)
    if array.ndim == 2:
        return np.asarray(cv2.cvtColor(array, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    if array.shape[2] == 4:
        # A transparent PNG of black text decodes as black on black otherwise.
        alpha = array[:, :, 3:4].astype(np.float32) / 255.0
        blended = array[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
        return np.asarray(blended.round(), dtype=np.uint8)
    return np.asarray(array[:, :, :3], dtype=np.uint8)


def is_pdf(raw: bytes) -> bool:
    """PDFs may carry junk before the header; readers look in the first 1 KB."""
    return b"%PDF-" in raw[:1024]


def _pdf_pages(raw: bytes) -> Iterator[Image]:
    """Render each page of a PDF in turn, holding pdfium only while rendering."""
    pdfium = importlib.import_module("pypdfium2")
    with _PDFIUM:
        try:
            document: Any = pdfium.PdfDocument(raw)
        except pdfium.PdfiumError as exc:
            raise ValueError(
                f"เปิดไฟล์ PDF ไม่ได้ อาจเสียหายหรือตั้งรหัสผ่านไว้ (cannot open this PDF): {exc}"
            ) from exc
        count = len(document)
    try:
        for index in range(count):
            with _PDFIUM:
                page: Any = document[index]
                try:
                    width, height = (float(v) for v in page.get_size())
                    scale = PDF_DPI / 72
                    pixels = width * height * scale * scale
                    if pixels > MAX_PAGE_PIXELS:
                        scale *= math.sqrt(MAX_PAGE_PIXELS / pixels)
                    bitmap: Any = page.render(scale=scale, rev_byteorder=False)
                    image = _bgr(np.array(bitmap.to_numpy(), dtype=np.uint8))
                finally:
                    page.close()
            yield image
    finally:
        with _PDFIUM:
            document.close()


def _image_pages(raw: bytes) -> Iterator[Image]:
    """Decode an image file; every page of a multi-page TIFF."""
    buffer = np.frombuffer(raw, dtype=np.uint8)
    if raw[:4] in (b"II*\x00", b"MM\x00*"):
        ok, frames = cv2.imdecodemulti(buffer, cv2.IMREAD_COLOR)
        if ok and frames:
            for frame in frames:
                yield _bgr(np.asarray(frame))
            return
    # IMREAD_COLOR turns a phone photo upright by its EXIF orientation; only a
    # picture with an alpha channel is decoded as is, to lay it on white.
    unchanged = cv2.imdecode(buffer, cv2.IMREAD_UNCHANGED)
    if unchanged is None:
        raise ValueError(
            "อ่านไฟล์นี้เป็นรูปภาพหรือ PDF ไม่ได้ (not an image or a PDF this can read) — "
            "รองรับ .png .jpg .tif .bmp .webp และ .pdf"
        )
    if unchanged.ndim == 3 and unchanged.shape[2] == 4:
        yield _bgr(np.asarray(unchanged))
        return
    color = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    yield _bgr(np.asarray(color if color is not None else unchanged))


def pages(raw: bytes) -> Iterator[Image]:
    """Every page of an uploaded document, as BGR images, one at a time."""
    if not raw:
        raise ValueError("ไฟล์ว่างเปล่า (the upload is empty)")
    return _pdf_pages(raw) if is_pdf(raw) else _image_pages(raw)


# --- the whole pipeline -----------------------------------------------------


class Scan(NamedTuple):
    """A document read, ready to save."""

    markdown: str
    pages: int
    lines: int
    tables: int
    elapsed: float


def read_document(raw: bytes, source: str, when: datetime | None = None) -> Scan:
    """Bytes in, Markdown out.

    Both the GUI and ``ocr.py`` come through here, so they produce the same
    ``.md`` from the same file.
    """
    began = time.perf_counter()
    model = reader()
    laid_out: list[list[Block]] = []
    lines = 0
    for image in pages(raw):
        page = model.read(image)
        lines += sum(len(row) for row in page.rows)
        laid_out.append(layout(page))
    tables = sum(1 for page in laid_out for block in page if isinstance(block, Table))
    markdown = render_markdown(
        laid_out,
        source=source,
        model=MODEL_LABEL,
        when=when if when is not None else datetime.now(),
    )
    return Scan(markdown, len(laid_out), lines, tables, time.perf_counter() - began)
