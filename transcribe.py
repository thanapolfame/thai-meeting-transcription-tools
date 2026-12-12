#!/usr/bin/env python3
"""Transcribe a Thai meeting recording to Markdown and Word, offline, on the CPU.

    ./transcribe.py meeting.m4a             -> meeting.md, meeting.docx
    ./transcribe.py meeting.m4a -o notes.md -> notes.md, notes.docx
    ./transcribe.py meeting.m4a --no-docx   -> meeting.md only
    ./transcribe.py meeting.m4a --boost "Paxa Labs" สมชาย  -> favour these names
    ./transcribe.py --install

The same transcription is the third tab of the GUI.  It needs a one-time setup:
``--install`` puts the packages from ``requirements-asr.txt`` into this Python
and downloads Paxa PoopeyASR-50M (about 60 MB) into ``~/.thairepair/asr``.
After that nothing touches the network.  The ``.docx`` is the Markdown sent
through pandoc (``convert.py --install-pandoc``); without pandoc only the
``.md`` is written, and the exit status says so.
"""

import argparse
from pathlib import Path

from thairepair import asr, pandoc
from thairepair.convert import md_to_docx
from thairepair.transcript import boost_terms


def _install() -> int:
    """Install whatever is missing, printing progress as it goes."""
    try:
        folder = asr.install(progress=lambda message: print(f"  {message}"))
    except ValueError as exc:
        print(f"transcribe.py: {exc}")
        return 1
    print(f"transcribe.py: {asr.MODEL_NAME} -> {folder}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="?", type=Path, help="the recording to transcribe")
    parser.add_argument(
        "-o", "--output", type=Path, help="the .md to write (default: alongside the input)"
    )
    parser.add_argument(
        "--no-docx", action="store_true", help="write the .md only, even if pandoc is installed"
    )
    parser.add_argument(
        "--boost",
        nargs="+",
        action="extend",
        default=[],
        metavar="TERM",
        help="names and terms to favour (people, products, projects); "
        "each argument may also hold several, separated by commas",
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
    boost_args: list[str] = args.boost

    if install:
        return _install()
    if input_path is None:
        parser.error("ต้องระบุไฟล์เสียง (a recording is required)")

    if not asr.ready():
        print("transcribe.py: ยังติดตั้งระบบถอดเสียงไม่ครบ — สั่ง transcribe.py --install ก่อน")
        print("transcribe.py: speech recognition is not installed; run transcribe.py --install")
        return 3

    # Imported only now: it needs NumPy, which --install may be about to fetch.
    from thairepair import speech

    markdown_path = output_path or input_path.with_suffix(".md")
    try:
        boost = boost_terms("\n".join(boost_args))
        minutes = speech.transcribe_recording(
            input_path.read_bytes(), input_path.name, boost=boost
        )
    except (ValueError, OSError) as exc:
        print(f"transcribe.py: {exc}")
        return 1
    if minutes.ignored:
        print(
            "transcribe.py: ไม่ได้ใช้คำเฉพาะเหล่านี้ เพราะโมเดลเขียนตัวเลขหรืออักขระบางตัวไม่ได้ "
            f"(boost terms left out, the model cannot write them): {', '.join(minutes.ignored)}"
        )
    markdown_path.write_text(minutes.markdown, encoding="utf-8")
    print(
        f"transcribe.py: {input_path} -> {markdown_path} "
        f"({minutes.duration / 60:.1f} min of audio in {minutes.elapsed:.1f} s)"
    )

    if no_docx:
        return 0
    if not pandoc.available():
        print("transcribe.py: ไม่ได้สร้าง .docx เพราะยังไม่มี pandoc (convert.py --install-pandoc)")
        return 4
    docx_path = markdown_path.with_suffix(".docx")
    try:
        docx_path.write_bytes(md_to_docx(minutes.markdown))
    except ValueError as exc:
        print(f"transcribe.py: {exc}")
        return 1
    print(f"transcribe.py: {input_path} -> {docx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
