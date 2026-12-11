"""A local browser front end: drop in a transcript, get the repaired files back.

Started by ``gui.py``.  It binds to the loopback interface only — the transcript
is read, repaired and handed back inside the one machine, and nothing is written
to disk except by the browser's own download.

The first two tabs have one endpoint each:

- ``POST /repair`` takes the raw file bytes and answers with JSON holding the
  repaired text and the report CSV, which the page saves as two downloads.
- ``POST /convert`` takes a ``.md`` or a ``.docx`` and answers with the *other
  one*, as raw bytes — the file itself is the body, so there is no JSON to
  unwrap.  Errors still come back as JSON, and the page tells them apart by the
  status.

The converter needs pandoc, which is a binary rather than a Python package and
so is the one thing here that may be missing.  ``GET /capabilities`` says
whether it is, and ``POST /pandoc/install`` fetches it; the tab reports itself
as unavailable rather than failing on upload.  See :mod:`thairepair.pandoc`.

The third tab transcribes a meeting recording, offline and on the CPU:

- ``POST /transcribe`` takes the raw audio and answers with JSON holding the
  transcript as Markdown and, when pandoc is installed, the same transcript as
  a ``.docx`` in base64.  The ``.docx`` is built here rather than in the page so
  the decision of whether there is one stays in Python.
- ``POST /asr/install`` installs the packages and downloads the model, and
  ``GET /capabilities`` says which of them are missing.  See
  :mod:`thairepair.asr`.  :mod:`thairepair.speech` needs NumPy, so it is
  imported only inside the request that uses it, once everything is in place.

The fourth tab reads a scanned document, offline and on the CPU, the same way:

- ``POST /ocr`` takes an image or a PDF and answers with JSON holding the text
  as Markdown (tables as pipe tables) and, when pandoc is installed, a
  ``.docx`` in base64.
- ``POST /ocr/install`` installs the packages and downloads the model, and
  ``GET /capabilities`` says which are missing.  See :mod:`thairepair.ocr`;
  :mod:`thairepair.ocr_engine` needs NumPy and OpenCV, so it is imported only
  inside the request.
"""

import base64
import json
import webbrowser
from collections import Counter
from collections.abc import Mapping
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlparse

from . import asr, ocr, pandoc
from .convert import DOCX_TYPE, MARKDOWN_TYPE, docx_to_md, has_media, md_to_docx
from .lexicon import default_lexicon
from .repair import Change, load_overrides, repair_text, report_csv
from .spellcheck import Misspelling, find_misspellings, spell_report_csv

PAGE = Path(__file__).with_name("webgui.html")
DEFAULT_WORDS = Path(__file__).parent.parent / "resource" / "word.csv"

#: Office machines produce Thai text in either of these.  UTF-8 is tried first
#: and is strict enough to reject a cp874 file, so the order does the detecting.
ENCODINGS = ("utf-8-sig", "cp874")

#: A transcript is a text file; anything this large is a mistake, and the whole
#: body is held in memory.
MAX_BYTES = 32 * 1024 * 1024

#: A recording is another matter: an hour of meeting is 60 MB as .m4a and over
#: 600 MB as .wav.  It is still held in memory whole, so there is a ceiling.
MAX_AUDIO_BYTES = 1024 * 1024 * 1024

#: A scanned PDF is a picture per page: a 100-page scan at 300 DPI in colour
#: can pass 100 MB.  The pages are rendered one at a time, but the upload is
#: still held whole.
MAX_DOCUMENT_BYTES = 256 * 1024 * 1024


#: Endpoints whose uploads may exceed :data:`MAX_BYTES`.
UPLOAD_LIMITS: dict[str, int] = {
    "/transcribe": MAX_AUDIO_BYTES,
    "/ocr": MAX_DOCUMENT_BYTES,
}


def decode(raw: bytes) -> tuple[str, str]:
    """Decode uploaded bytes, returning the text and the encoding that worked."""
    for encoding in ENCODINGS:
        try:
            return raw.decode(encoding), encoding
        except UnicodeDecodeError:
            continue
    # cp874 maps almost every byte, so reaching here means the file is binary.
    raise ValueError("ไม่สามารถอ่านไฟล์นี้เป็นข้อความได้ (not a text file)")


def _flag(params: Mapping[str, list[str]], name: str, default: bool) -> bool:
    """Read one checkbox out of the query string.

    ``parse_qs`` hands back untyped lists, so the value is pinned to ``str``
    here and every caller downstream sees a plain ``bool``.
    """
    values: list[str] = params.get(name, [])
    if not values:
        return default
    value: str = values[0]
    return value not in ("0", "false", "")


def repair_upload(raw: bytes, params: Mapping[str, list[str]]) -> dict[str, Any]:
    """Repair one uploaded file and build the JSON payload for the page."""
    text, encoding = decode(raw)
    overrides: dict[str, str] = (
        load_overrides(DEFAULT_WORDS) if DEFAULT_WORDS.exists() else {}
    )

    fixed, changes = repair_text(
        text,
        overrides=overrides,
        aggressive=_flag(params, "aggressive", False),
        do_normalize=_flag(params, "normalize", True),
        do_join_words=_flag(params, "join_words", True),
        do_collapse_spaces=_flag(params, "collapse_spaces", True),
        do_replace=_flag(params, "replace", True),
        do_yamok=_flag(params, "yamok", True),
        do_space_numbers=_flag(params, "space_numbers", True),
    )

    counts: Counter[str] = Counter(
        change.rule if change.applied else "unresolved" for change in changes
    )

    # Off by default: on a long transcript it is the slowest thing here, and it
    # is a review aid rather than part of the repair.  ``None`` — not an empty
    # string — is what tells the page there is no third file to offer, so a run
    # that legitimately finds nothing still downloads a header-only CSV.
    spell: list[Misspelling] | None = (
        find_misspellings(fixed) if _flag(params, "spell_check", False) else None
    )

    return {
        "fixed": fixed,
        "report": report_csv(changes),
        "encoding": encoding,
        "lines": text.count("\n") + 1,
        "counts": [{"rule": rule, "n": n} for rule, n in counts.most_common()],
        "unresolved": _unresolved_preview(changes),
        "spell_report": None if spell is None else spell_report_csv(spell),
        "spell": [] if spell is None else _spell_preview(spell),
    }


#: Uploaded extension → what it converts to.  The extension is the whole of the
#: direction: a ``.md`` can only become a ``.docx`` and the reverse, so asking
#: the page to state it as well would only be one more thing to get out of step.
CONVERT_TO: dict[str, str | None] = {
    ".md": "docx",
    ".markdown": "docx",
    ".txt": None,  # named so the error can say why, rather than "unknown type"
    ".docx": "md",
}


def convert_upload(raw: bytes, name: str) -> tuple[bytes, str, str]:
    """Convert one uploaded file, returning its bytes, content type and name."""
    stem, _, suffix = name.rpartition(".")
    target = CONVERT_TO.get(f".{suffix.lower()}", "unsupported")

    if target == "docx":
        # Word on a Thai Windows machine still writes TIS-620, and a .md saved
        # out of it arrives the same way — so the repair tab's decoding applies
        # here too.
        text, _ = decode(raw)
        return md_to_docx(text), DOCX_TYPE, f"{stem}.docx"

    if target == "md":
        return docx_to_md(raw).encode("utf-8"), MARKDOWN_TYPE, f"{stem}.md"

    if target is None:
        raise ValueError(
            "แท็บนี้แปลงระหว่าง .md กับ .docx เท่านั้น — ไฟล์ .txt ใช้แท็บซ่อมไฟล์ "
            "(the converter takes .md and .docx; .txt belongs on the repair tab)"
        )
    raise ValueError(
        f"ไม่รองรับไฟล์ชนิดนี้ (unsupported file type: .{suffix.lower()}) — "
        "รองรับ .md และ .docx"
    )


def transcribe_upload(raw: bytes, name: str) -> dict[str, Any]:
    """Transcribe one uploaded recording and build the JSON payload for the page."""
    if not raw:
        raise ValueError("ไฟล์ว่างเปล่า (the upload is empty)")
    if not asr.ready():
        raise ValueError(
            "ยังติดตั้งระบบถอดเสียงไม่ครบ กดปุ่มติดตั้งก่อน "
            "(speech recognition is not installed yet)"
        )
    # Imported here, not at the top: it needs NumPy, which this server must be
    # able to start without, and the repair tab must never pay for.
    from . import speech

    minutes = speech.transcribe_recording(raw, name)
    stem = name.rpartition(".")[0] or name

    # ``None``, not an error, when pandoc is missing: the .md is the transcript
    # and stands on its own, and the page says how to get the .docx as well.
    docx: str | None = None
    if pandoc.available():
        docx = base64.b64encode(md_to_docx(minutes.markdown)).decode("ascii")

    return {
        "stem": stem,
        "markdown": minutes.markdown,
        "docx": docx,
        "duration": round(minutes.duration, 1),
        "segments": minutes.segments,
        "elapsed": round(minutes.elapsed, 1),
    }


def ocr_upload(raw: bytes, name: str) -> dict[str, Any]:
    """Read one uploaded image or PDF and build the JSON payload for the page."""
    if not raw:
        raise ValueError("ไฟล์ว่างเปล่า (the upload is empty)")
    if not ocr.ready():
        raise ValueError(
            "ยังติดตั้งระบบอ่านเอกสารไม่ครบ กดปุ่มติดตั้งก่อน "
            "(document OCR is not installed yet)"
        )
    # Imported here, not at the top: it needs NumPy and OpenCV, which this
    # server must be able to start without.
    from . import ocr_engine

    scan = ocr_engine.read_document(raw, name)
    stem = name.rpartition(".")[0] or name

    docx: str | None = None
    if pandoc.available():
        docx = base64.b64encode(md_to_docx(scan.markdown)).decode("ascii")

    return {
        "stem": stem,
        "markdown": scan.markdown,
        "docx": docx,
        "pages": scan.pages,
        "lines": scan.lines,
        "tables": scan.tables,
        "elapsed": round(scan.elapsed, 1),
    }


def ocr_capabilities() -> dict[str, Any]:
    """What the document tab needs to choose between a drop zone and a button."""
    current = ocr.status()
    return {
        "ready": not current.missing_packages and current.model,
        "missing_packages": current.missing_packages,
        "model": current.model,
        # Not part of "ready": without pandoc the tab still produces the .md.
        "docx": pandoc.find() is not None,
        "download_mb": ocr.DOWNLOAD_MB,
        "model_name": ocr.MODEL_NAME,
        "model_url": ocr.MODEL_URL,
        "license_url": ocr.LICENSE_URL,
    }


def asr_capabilities() -> dict[str, Any]:
    """What the meeting tab needs to choose between a drop zone and a button."""
    current = asr.status(refresh=True)
    return {
        "ready": not current.missing_packages and current.model and current.ffmpeg,
        "missing_packages": current.missing_packages,
        "model": current.model,
        "ffmpeg": current.ffmpeg,
        # Not part of "ready": without pandoc the tab still produces the .md.
        "docx": pandoc.find() is not None,
        "download_mb": asr.DOWNLOAD_MB,
        "model_name": asr.MODEL_NAME,
        "model_url": asr.MODEL_URL,
        "license_url": asr.LICENSE_URL,
    }


def _unresolved_preview(changes: list[Change]) -> list[dict[str, Any]]:
    """The review queue, capped — the page shows it, it does not page through it."""
    return [
        {"line": change.line, "before": change.before}
        for change in changes
        if not change.applied
    ][:50]


def _spell_preview(found: list[Misspelling]) -> list[dict[str, Any]]:
    """The unknown words, capped the same way — the CSV is the complete list."""
    return [
        {
            "word": item.word,
            "count": item.count,
            "line": item.line,
            "context": item.context,
        }
        for item in found
    ][:50]


def _upload_name(params: Mapping[str, list[str]]) -> str:
    """The uploaded file's name, which the page sends in the query string."""
    names: list[str] = params.get("name", [])
    if not names:
        raise ValueError("ไม่ทราบชื่อไฟล์ (the upload carried no file name)")
    name: str = names[0]
    return name


class Handler(BaseHTTPRequestHandler):
    """The whole app: one page, one endpoint."""

    server_version = "thairepair"

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/":
            self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
            return
        if path == "/capabilities":
            # ``refresh`` so a pandoc installed since the page loaded is seen.
            found = pandoc.find(refresh=True)
            self._send_json(
                HTTPStatus.OK,
                {
                    "pandoc": found is not None,
                    "version": pandoc.version(),
                    # False here means there is no archive to fetch for this
                    # machine, so the page must offer instructions, not a button.
                    "installable": pandoc.asset_suffix() is not None,
                    "asr": asr_capabilities(),
                    "ocr": ocr_capabilities(),
                },
            )
            return
        self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if url.path == "/pandoc/install":
            self._install_pandoc()
            return
        if url.path == "/asr/install":
            self._install_asr()
            return
        if url.path == "/ocr/install":
            self._install_ocr()
            return
        if url.path not in ("/repair", "/convert", "/transcribe", "/ocr"):
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")
            return

        length = int(self.headers.get("Content-Length") or 0)
        limit = UPLOAD_LIMITS.get(url.path, MAX_BYTES)
        if length > limit:
            self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "ไฟล์ใหญ่เกินไป (file too large)")
            return

        raw = self.rfile.read(length)
        params = parse_qs(url.query)
        try:
            if url.path == "/repair":
                self._send_json(HTTPStatus.OK, repair_upload(raw, params))
            elif url.path == "/transcribe":
                self._send_json(
                    HTTPStatus.OK, transcribe_upload(raw, _upload_name(params))
                )
            elif url.path == "/ocr":
                self._send_json(HTTPStatus.OK, ocr_upload(raw, _upload_name(params)))
            else:
                self._send_converted(raw, params)
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))

    def _send_converted(self, raw: bytes, params: Mapping[str, list[str]]) -> None:
        """Answer ``/convert`` with the converted file as the body."""
        name = _upload_name(params)

        # Asked before converting: pandoc drops the images on the way through,
        # so afterwards there is nothing left to notice.
        dropped = name.lower().endswith(".docx") and has_media(raw)

        body, content_type, filename = convert_upload(raw, name)
        # The body is the file, so what the page needs to know travels in the
        # headers rather than alongside it.
        extra: list[tuple[str, str]] = [("X-Thairepair-Filename", quote(filename))]
        if dropped:
            extra.append(("X-Thairepair-Media", "1"))
        self._send(HTTPStatus.OK, body, content_type, extra)

    def _install_pandoc(self) -> None:
        """Download pandoc, then report where it landed.

        This blocks for as long as the download takes, and the page shows a
        spinner meanwhile.  Streaming the progress would need a second protocol
        for one button that is pressed at most once per machine.
        """
        try:
            path = pandoc.install()
        except ValueError as exc:
            self._error(HTTPStatus.BAD_GATEWAY, str(exc))
            return
        self._send_json(
            HTTPStatus.OK, {"pandoc": True, "path": str(path), "version": pandoc.version()}
        )

    def _install_asr(self) -> None:
        """Install the speech packages and model, blocking like the pandoc button.

        The longest wait in the app (a few minutes on a slow line), and still
        one request: it happens once per machine, and the page says so.
        """
        try:
            asr.install()
        except ValueError as exc:
            self._error(HTTPStatus.BAD_GATEWAY, str(exc))
            return
        self._send_json(HTTPStatus.OK, asr_capabilities())

    def _install_ocr(self) -> None:
        """Install the OCR packages and model, blocking like the other buttons."""
        try:
            ocr.install()
        except ValueError as exc:
            self._error(HTTPStatus.BAD_GATEWAY, str(exc))
            return
        self._send_json(HTTPStatus.OK, ocr_capabilities())

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._send_json(status, {"error": message})

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _send(
        self,
        status: HTTPStatus,
        body: bytes,
        content_type: str,
        extra: list[tuple[str, str]] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if extra:
            for header, value in extra:
                self.send_header(header, value)
            # ``fetch`` hides a response header from the page unless it is
            # named here, even same-origin.
            self.send_header(
                "Access-Control-Expose-Headers",
                ", ".join(header for header, _ in extra),
            )
        # The page is regenerated on every start; a cached copy would strand the
        # user on an old one after an update.
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        """Silence the per-request log; the console shows the URL and errors only."""


def serve(host: str = "127.0.0.1", port: int = 0, open_browser: bool = True) -> None:
    """Serve the page until interrupted.

    ``port=0`` takes whatever the OS has free, so two copies never collide.
    """
    # Loading the 62k-entry lexicon takes a moment.  Do it before the browser
    # opens, so the first repair is not the one that waits for it.
    print("thairepair: กำลังโหลดพจนานุกรม (loading lexicon)…")
    default_lexicon()

    # Said at startup rather than on the first upload: a user who needs the
    # converter should learn it is unavailable before they have a file in hand.
    installed = pandoc.version()
    if installed is None:
        print("thairepair: ยังไม่มี pandoc — แท็บแปลงไฟล์จะให้กดติดตั้งก่อน (pandoc not found)")
    else:
        print(f"thairepair: พบ pandoc {installed} (converter ready)")
    if asr.ready():
        print(f"thairepair: พบ {asr.MODEL_NAME} (transcription ready)")
    else:
        print("thairepair: ยังไม่ได้ติดตั้งระบบถอดเสียง — แท็บถอดเสียงจะให้กดติดตั้งก่อน")
    if ocr.ready():
        print(f"thairepair: พบ {ocr.MODEL_NAME} (document OCR ready)")
    else:
        print("thairepair: ยังไม่ได้ติดตั้งระบบอ่านเอกสาร — แท็บอ่านเอกสารจะให้กดติดตั้งก่อน")

    with ThreadingHTTPServer((host, port), Handler) as httpd:
        bound: int = int(httpd.server_address[1])
        url = f"http://{host}:{bound}/"
        print(f"thairepair: เปิดหน้าเว็บที่ {url}")
        print("thairepair: กด Ctrl+C เพื่อปิด (press Ctrl+C to stop)")
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nthairepair: ปิดแล้ว (stopped)")
