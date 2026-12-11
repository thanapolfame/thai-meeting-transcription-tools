#!/usr/bin/env python3
"""Transcribe a Thai meeting recording to Markdown and Word, offline, on the CPU.

    ./transcribe.py meeting.m4a             -> meeting.md, meeting.docx
    ./transcribe.py meeting.m4a -o notes.md -> notes.md, notes.docx
    ./transcribe.py meeting.m4a --no-docx   -> meeting.md only
    ./transcribe.py meeting.m4a --speakers  -> each paragraph labelled ผู้พูด N
    ./transcribe.py meeting.m4a --num-speakers 3
    ./transcribe.py --install
    ./transcribe.py --install-speakers

The same transcription is the third tab of the GUI.  It needs a one-time setup:
``--install`` puts the packages from ``requirements-asr.txt`` into this Python
and downloads OpenThai2.1 ASR Edge (about 140 MB) into ``~/.thairepair/asr``.
After that nothing touches the network.  The ``.docx`` is the Markdown sent
through pandoc (``convert.py --install-pandoc``); without pandoc only the
``.md`` is written, and the exit status says so.

``--speakers`` labels each paragraph with who said it.  That is an optional
extra (``--install-speakers``, about 45 MB) and makes a run about five times
slower; ``--num-speakers N`` says how many people there are, which is more
reliable than letting it guess, and implies ``--speakers``.
"""

import argparse
from pathlib import Path

from thairepair import asr, pandoc
from thairepair.convert import md_to_docx
from thairepair.speakers import MAX_SPEAKERS


def _install() -> int:
    """Install whatever is missing, printing progress as it goes."""
    try:
        folder = asr.install(progress=lambda message: print(f"  {message}"))
    except ValueError as exc:
        print(f"transcribe.py: {exc}")
        return 1
    print(f"transcribe.py: {asr.MODEL_NAME} -> {folder}")
    return 0


def _install_speakers() -> int:
    """Fetch the speaker-diarization extra, printing progress as it goes."""
    try:
        folder = asr.install_diarization(progress=lambda message: print(f"  {message}"))
    except ValueError as exc:
        print(f"transcribe.py: {exc}")
        return 1
    print(f"transcribe.py: speaker diarization -> {folder}")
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
        "--speakers", action="store_true", help="label each paragraph with who said it"
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        metavar="N",
        help=f"how many people speak (1-{MAX_SPEAKERS}); implies --speakers",
    )
    parser.add_argument(
        "--install",
        action="store_true",
        help="install the packages and download the model, then exit",
    )
    parser.add_argument(
        "--install-speakers",
        action="store_true",
        help="install the speaker-diarization extra, then exit",
    )
    args = parser.parse_args(argv)

    # argparse hands back a Namespace of Any; pin the types at the boundary.
    input_path: Path | None = args.input
    output_path: Path | None = args.output
    no_docx: bool = args.no_docx
    install: bool = args.install
    install_speakers: bool = args.install_speakers
    num_speakers: int | None = args.num_speakers
    speakers: bool = args.speakers or num_speakers is not None

    if install:
        return _install()
    if install_speakers:
        return _install_speakers()
    if num_speakers is not None and not 1 <= num_speakers <= MAX_SPEAKERS:
        parser.error(f"--num-speakers must be 1-{MAX_SPEAKERS}")
    if input_path is None:
        parser.error("ต้องระบุไฟล์เสียง (a recording is required)")

    if not asr.ready():
        print("transcribe.py: ยังติดตั้งระบบถอดเสียงไม่ครบ — สั่ง transcribe.py --install ก่อน")
        print("transcribe.py: speech recognition is not installed; run transcribe.py --install")
        return 3
    if speakers and not asr.diarize_ready():
        print("transcribe.py: ยังไม่ได้ติดตั้งส่วนแยกผู้พูด — สั่ง transcribe.py --install-speakers ก่อน")
        print("transcribe.py: speaker diarization is not installed; run --install-speakers")
        return 3

    # Imported only now: it needs NumPy, which --install may be about to fetch.
    from thairepair import speech

    markdown_path = output_path or input_path.with_suffix(".md")
    try:
        minutes = speech.transcribe_recording(
            input_path.read_bytes(),
            input_path.name,
            speakers=speakers,
            num_speakers=num_speakers,
        )
    except (ValueError, OSError) as exc:
        print(f"transcribe.py: {exc}")
        return 1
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
