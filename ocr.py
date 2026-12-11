#!/usr/bin/env python3
"""Read a Thai scanned document or image to Markdown and Word, offline, on the CPU.

    ./ocr.py scan.pdf               -> scan.md, scan.docx
    ./ocr.py page.png -o notes.md   -> notes.md, notes.docx
    ./ocr.py scan.pdf --no-docx     -> scan.md only
    ./ocr.py --install

The same reading is the fourth tab of the GUI.  It needs a one-time setup:
``--install`` puts the packages from ``requirements-ocr.txt`` into this Python
and downloads OpenThai2.2 OCR Text (about 7 MB) into ``~/.thairepair/ocr``.
After that nothing touches the network.  Tables come out as Markdown tables,
rebuilt from where the text sits on the page.  The ``.docx`` is the Markdown
sent through pandoc (``convert.py --install-pandoc``); without pandoc only the
``.md`` is written, and the exit status says so.
"""

import argparse
from pathlib import Path

from thairepair import ocr, pandoc
from thairepair.convert import md_to_docx


def _install() -> int:
    """Install whatever is missing, printing progress as it goes."""
    try:
        folder = ocr.install(progress=lambda message: print(f"  {message}"))
    except ValueError as exc:
        print(f"ocr.py: {exc}")
        return 1
    print(f"ocr.py: {ocr.MODEL_NAME} -> {folder}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="?", type=Path, help="the image or PDF to read")
    parser.add_argument(
        "-o", "--output", type=Path, help="the .md to write (default: alongside the input)"
    )
    parser.add_argument(
        "--no-docx", action="store_true", help="write the .md only, even if pandoc is installed"
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="install the packages and download the model, then exit",
    )
    args = parser.parse_args(argv)

    # argparse hands back a Namespace of Any; pin the types at the boundary.
    input_path: Path | None = args.input
    output_path: Path | None = args.output
    no_docx: bool = args.no_docx
    install: bool = args.install

    if install:
        return _install()
    if input_path is None:
        parser.error("ต้องระบุไฟล์รูปภาพหรือ PDF (an image or a PDF is required)")

    if not ocr.ready():
        print("ocr.py: ยังติดตั้งระบบอ่านเอกสารไม่ครบ — สั่ง ocr.py --install ก่อน")
        print("ocr.py: document OCR is not installed; run ocr.py --install")
        return 3

    # Imported only now: it needs NumPy and OpenCV, which --install may be
    # about to fetch.
    from thairepair import ocr_engine

    markdown_path = output_path or input_path.with_suffix(".md")
    try:
        scan = ocr_engine.read_document(input_path.read_bytes(), input_path.name)
    except (ValueError, OSError) as exc:
        print(f"ocr.py: {exc}")
        return 1
    markdown_path.write_text(scan.markdown, encoding="utf-8")
    print(
        f"ocr.py: {input_path} -> {markdown_path} "
        f"({scan.pages} pages, {scan.tables} tables, in {scan.elapsed:.1f} s)"
    )

    if no_docx:
        return 0
    if not pandoc.available():
        print("ocr.py: ไม่ได้สร้าง .docx เพราะยังไม่มี pandoc (convert.py --install-pandoc)")
        return 4
    docx_path = markdown_path.with_suffix(".docx")
    try:
        docx_path.write_bytes(md_to_docx(scan.markdown))
    except ValueError as exc:
        print(f"ocr.py: {exc}")
        return 1
    print(f"ocr.py: {input_path} -> {docx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
